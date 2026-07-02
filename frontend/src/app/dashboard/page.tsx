"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import { io, Socket } from "socket.io-client";
import {
    Chart as ChartJS,
    CategoryScale,
    LinearScale,
    PointElement,
    LineElement,
    BarElement,
    Filler,
    Tooltip,
} from "chart.js";
import { Line, Bar } from "react-chartjs-2";
import Navbar from "@/components/Navbar";
import SeatingMap from "@/components/SeatingMap";
import AuthGuard from "@/components/AuthGuard";
import { startExam, stopExam, getLiveStats, getReports, getVideoFeedUrl, uploadVideo, getUploadStatus, getReportDownloadUrl, getProcessedVideoUrl, deleteReport, isAuthenticated, logout, getMe, getActiveCameras } from "@/lib/api";
import type { Student, LiveStats } from "@/types";
import styles from "./dashboard.module.css";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, BarElement, Filler, Tooltip);

function getSeverity(score: number) {
    if (score < 0.4) return "normal";
    if (score < 0.6) return "low";
    if (score < 0.8) return "medium";
    return "high";
}

function getSeverityColor(severity: string) {
    const map: Record<string, string> = { normal: "#22c55e", low: "#eab308", medium: "#f97316", high: "#ef4444" };
    return map[severity] || "#94a3b8";
}

export default function DashboardPage() {
    const [isRunning, setIsRunning] = useState(false);
    const [sessionId, setSessionId] = useState<string | null>(null);
    const [stats, setStats] = useState<LiveStats | null>(null);
    const [timelineData, setTimelineData] = useState<{ time: string; risk: number }[]>([]);
    const [reports, setReports] = useState<any[]>([]);
    const [activePanel, setActivePanel] = useState("overview");
    const [eventLog, setEventLog] = useState<{ time: string; text: string; level: string }[]>([]);
    const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

    // Upload state
    const [uploading, setUploading] = useState(false);
    const [uploadSessionId, setUploadSessionId] = useState<string | null>(null);
    const [uploadProgress, setUploadProgress] = useState(0);
    const [uploadStatus, setUploadStatus] = useState<string>("");
    const [uploadResult, setUploadResult] = useState<{
        output_video?: string;
        pdf_report?: string;
        download_pdf_url?: string;
    } | null>(null);
    const uploadPollRef = useRef<ReturnType<typeof setInterval> | null>(null);
    const fileInputRef = useRef<HTMLInputElement>(null);

    // Recorded live session video
    const [recordedVideos, setRecordedVideos] = useState<{ camera_name: string; filename: string }[]>([]);

    // Multi-camera state
    const [activeCameraIds, setActiveCameraIds] = useState<number[]>([]);
    const [focusedCamera, setFocusedCamera] = useState<number | null>(null);

    // WebSocket alert state
    const [alerts, setAlerts] = useState<{ id: number; student_id: number; risk_score: number; severity: string; behavior: string; timestamp: string }[]>([]);
    const socketRef = useRef<Socket | null>(null);
    const alertIdRef = useRef(0);

    const fetchStats = useCallback(async () => {
        try {
            const rawData = await getLiveStats();
            
            // Aggregate all camera stats into a single LiveStats object for the dashboard
            let aggStudents: Student[] = [];
            let maxFps = 0;
            let maxDuration = 0;
            let aggSessionId: string | null = null;
            let isRunning = false;
            
            for (const camId in rawData) {
                const camStats = rawData[camId] as any;
                if (!camStats) continue;
                if (camStats.is_running) isRunning = true;
                if (camStats.session_id) aggSessionId = camStats.session_id;
                if (camStats.fps > maxFps) maxFps = camStats.fps;
                if (camStats.duration > maxDuration) maxDuration = camStats.duration;
                if (camStats.students) {
                    const mappedStudents = camStats.students.map((s: any) => ({
                        ...s,
                        // Uniquify ID if multiple cameras are running
                        id: Object.keys(rawData).length > 1 ? `${camId}-${s.id}` : s.id
                    }));
                    aggStudents = aggStudents.concat(mappedStudents);
                }
            }
            
            const data: LiveStats = {
                status: isRunning ? "running" : "idle",
                session_id: aggSessionId,
                total_students: aggStudents.length,
                students: aggStudents,
                fps: maxFps,
                frame_count: 0,
                duration: maxDuration,
            };
            
            setStats(data);

            const now = new Date();
            const label = now.toLocaleTimeString("en-US", { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
            const maxRisk = data.students?.length > 0 ? Math.max(...data.students.map((s) => s.risk_score)) : 0;
            setTimelineData((prev) => {
                const next = [...prev, { time: label, risk: maxRisk }];
                return next.length > 60 ? next.slice(-60) : next;
            });

            data.students?.forEach((s) => {
                if (s.risk_score > 0.4) {
                    const sev = getSeverity(s.risk_score);
                    setEventLog((prev) => [
                        { time: label, text: `Student ${s.id} — ${sev.toUpperCase()} risk (${(s.risk_score * 100).toFixed(0)}%)`, level: sev },
                        ...prev.slice(0, 99),
                    ]);
                }
            });
        } catch {
            // backend might be down
        }
    }, []);

    // ── WebSocket connection for real-time alerts + stats ──
    useEffect(() => {
        const wsUrl = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:5001";
        const socket = io(wsUrl, { transports: ["websocket", "polling"] });
        socketRef.current = socket;

        socket.on("risk_alert", (data: { student_id: number; risk_score: number; severity: string; behavior: string; timestamp: string }) => {
            const id = ++alertIdRef.current;
            setAlerts(prev => [...prev.slice(-9), { ...data, id }]);
            // Auto-dismiss after 8 seconds
            setTimeout(() => {
                setAlerts(prev => prev.filter(a => a.id !== id));
            }, 8000);
        });

        // Real-time stats pushed from backend every ~15 frames
        socket.on("stats_update", (rawData: Record<string, any>) => {
            let aggStudents: Student[] = [];
            let maxFps = 0;
            let maxDuration = 0;
            let aggSessionId: string | null = null;
            let wsIsRunning = false;

            for (const camId in rawData) {
                const camStats = rawData[camId];
                if (!camStats) continue;
                if (camStats.is_running) wsIsRunning = true;
                if (camStats.session_id) aggSessionId = camStats.session_id;
                if (camStats.fps > maxFps) maxFps = camStats.fps;
                if (camStats.duration > maxDuration) maxDuration = camStats.duration;
                if (camStats.students) {
                    const mapped = camStats.students.map((s: any) => ({
                        ...s,
                        id: Object.keys(rawData).length > 1 ? `${camId}-${s.id}` : s.id,
                    }));
                    aggStudents = aggStudents.concat(mapped);
                }
            }

            if (wsIsRunning) {
                setStats({
                    status: "running",
                    session_id: aggSessionId,
                    total_students: aggStudents.length,
                    students: aggStudents,
                    fps: maxFps,
                    frame_count: 0,
                    duration: maxDuration,
                });
            }
        });

        return () => { socket.disconnect(); };
    }, []);

    const handleStart = async () => {
        try {
            const data = await startExam();
            if (data.session_id) {
                setIsRunning(true);
                setSessionId(data.session_id);
                setActiveCameraIds(data.active_camera_ids || []);
                setFocusedCamera(null);
                setTimelineData([]);
                setEventLog([]);
                setRecordedVideos([]);
                pollRef.current = setInterval(fetchStats, 1000);
                fetchStats();
            } else {
                alert(data.error || "Failed to start");
            }
        } catch (err: unknown) {
            alert(`Failed to start exam. Is the backend running?\n${err instanceof Error ? err.message : ""}`);
        }
    };

    const handleStop = async () => {
        try {
            const result = await stopExam();
            setIsRunning(false);
            setActiveCameraIds([]);
            setFocusedCamera(null);
            if (pollRef.current) clearInterval(pollRef.current);
            const r = await getReports();
            setReports(r.reports || []);
            // Set recorded videos for download
            if (result.recorded_videos && result.recorded_videos.length > 0) {
                setRecordedVideos(result.recorded_videos);
            }
        } catch (err: unknown) {
            alert(`Failed to stop: ${err instanceof Error ? err.message : ""}`);
        }
    };

    // ── Upload handlers ──
    const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (!file) return;

        setUploading(true);
        setUploadProgress(0);
        setUploadStatus("Uploading...");
        setUploadResult(null);

        try {
            const data = await uploadVideo(file);
            if (data.error) {
                alert(data.error);
                setUploading(false);
                return;
            }

            setUploadSessionId(data.session_id);
            setUploadStatus("Processing video...");

            // Poll processing status
            uploadPollRef.current = setInterval(async () => {
                try {
                    const status = await getUploadStatus(data.session_id);
                    setUploadProgress(status.progress || 0);

                    if (status.status === "completed") {
                        if (uploadPollRef.current) clearInterval(uploadPollRef.current);
                        setUploadStatus("Complete!");
                        setUploadResult({
                            output_video: status.output_video,
                            pdf_report: status.pdf_report,
                            download_pdf_url: status.download_pdf_url,
                        });
                        setUploading(false);
                        // Refresh reports list
                        const r = await getReports();
                        setReports(r.reports || []);
                    } else if (status.status === "error") {
                        if (uploadPollRef.current) clearInterval(uploadPollRef.current);
                        setUploadStatus(`Error: ${status.error}`);
                        setUploading(false);
                    } else {
                        setUploadStatus(`Processing... ${status.processed_frames || 0}/${status.total_frames || "?"} frames`);
                    }
                } catch {
                    // continue polling
                }
            }, 2000);
        } catch (err: unknown) {
            alert(`Upload failed: ${err instanceof Error ? err.message : ""}`);
            setUploading(false);
        }

        // Reset file input
        if (fileInputRef.current) fileInputRef.current.value = "";
    };

    useEffect(() => {
        getReports().then((r) => setReports(r.reports || [])).catch(() => { });
        return () => {
            if (pollRef.current) clearInterval(pollRef.current);
            if (uploadPollRef.current) clearInterval(uploadPollRef.current);
        };
    }, []);

    const students = stats?.students || [];
    const maxRisk = students.length > 0 ? Math.max(...students.map((s) => s.risk_score)) : 0;
    const flagged = students.filter((s) => s.risk_score > 0.4).length;
    const dur = stats?.duration || 0;
    const mins = Math.floor(dur / 60).toString().padStart(2, "0");
    const secs = Math.floor(dur % 60).toString().padStart(2, "0");

    // Gauge SVG calculations
    const totalLen = 252;
    const dashLen = totalLen * maxRisk;
    const gaugeSev = getSeverity(maxRisk);
    const gaugeColor = getSeverityColor(gaugeSev);
    const angle = -180 + maxRisk * 180;
    const rad = (angle * Math.PI) / 180;
    const needleCx = 100 + 80 * Math.cos(rad);
    const needleCy = 100 + 80 * Math.sin(rad);

    // Average component scores
    const avgComp = { head_pose: 0, object: 0, movement: 0, interaction: 0 };
    if (students.length > 0) {
        students.forEach((s) => {
            avgComp.head_pose += s.components?.head_pose || 0;
            avgComp.object += s.components?.object || 0;
            avgComp.movement += s.components?.movement || 0;
            avgComp.interaction += s.components?.interaction || 0;
        });
        const n = students.length;
        avgComp.head_pose /= n; avgComp.object /= n;
        avgComp.movement /= n; avgComp.interaction /= n;
    }

    const sidebarLinks = [
        { id: "overview", label: "Overview", icon: "◻" },
        { id: "students", label: "Students", icon: "👤" },
        { id: "seating", label: "Seating Map", icon: "🪑" },
        { id: "upload", label: "Upload Video", icon: "📤" },
        { id: "reports", label: "Reports", icon: "📄" },
    ];

    return (
        <AuthGuard>
            <Navbar />
            <div className={styles.dashLayout}>
                {/* Sidebar */}
                <aside className={styles.sidebar}>
                    <nav className={styles.sidebarNav}>
                        {sidebarLinks.map((link) => (
                            <button
                                key={link.id}
                                className={`${styles.sidebarLink} ${activePanel === link.id ? styles.sidebarActive : ""}`}
                                onClick={() => setActivePanel(link.id)}
                            >
                                <span>{link.icon}</span>
                                {link.label}
                            </button>
                        ))}
                    </nav>
                </aside>

                {/* Main */}
                <main className={styles.main}>
                    {/* Top Bar */}
                    <header className={styles.topbar}>
                        <h1 className={styles.topbarTitle}>Proctoring Dashboard</h1>
                        <div className={styles.topbarRight}>
                            <div className={`${styles.sessionBadge} ${isRunning ? styles.sessionActive : ""}`}>
                                <span className={styles.sessionDot} />
                                <span>{isRunning ? `Session: ${sessionId}` : "Idle"}</span>
                            </div>
                            {!isRunning ? (
                                <button className="btn btn-sm btn-primary" onClick={handleStart}>▶ Start Exam</button>
                            ) : (
                                <button className="btn btn-sm btn-danger" onClick={handleStop}>⬛ Stop</button>
                            )}
                        </div>
                    </header>

                    {/* ── Overview Panel ── */}
                    {activePanel === "overview" && (
                        <div className={styles.panel}>
                            {/* Stat Cards */}
                            <div className={styles.statCards}>
                                <div className={styles.statCard}><span className={styles.statCardValue}>{students.length}</span><span className={styles.statCardLabel}>Students Tracked</span></div>
                                <div className={styles.statCard}><span className={styles.statCardValue}>{flagged}</span><span className={styles.statCardLabel}>Flagged</span></div>
                                <div className={styles.statCard}><span className={styles.statCardValue}>{stats?.fps || 0}</span><span className={styles.statCardLabel}>FPS</span></div>
                                <div className={styles.statCard}><span className={styles.statCardValue}>{mins}:{secs}</span><span className={styles.statCardLabel}>Duration</span></div>
                            </div>

                            <div className={styles.dashGrid}>
                                {/* Video Feed — Multi-Camera Grid / Focus */}
                                <div className="card" style={{ gridArea: "video" }}>
                                    <div className="card-header">
                                        <h3>{focusedCamera !== null ? `Camera ${focusedCamera}` : `Live Video Feed (${activeCameraIds.length} camera${activeCameraIds.length !== 1 ? "s" : ""})`}</h3>
                                        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                                            {focusedCamera !== null && (
                                                <button onClick={() => setFocusedCamera(null)} style={{ padding: "4px 12px", borderRadius: 8, border: "1px solid rgba(99,102,241,0.3)", background: "rgba(99,102,241,0.1)", color: "#a5b4fc", fontSize: 12, fontWeight: 600, cursor: "pointer" }}>← Grid View</button>
                                            )}
                                            {isRunning && <span className={styles.liveBadge}>● LIVE</span>}
                                        </div>
                                    </div>
                                    <div className={styles.videoContainer}>
                                        {isRunning && activeCameraIds.length > 0 ? (
                                            focusedCamera !== null ? (
                                                /* Focus mode: single camera full-width */
                                                // eslint-disable-next-line @next/next/no-img-element
                                                <img src={getVideoFeedUrl(focusedCamera)} alt={`Camera ${focusedCamera}`} className={styles.videoImg} />
                                            ) : (
                                                /* Grid mode: all cameras */
                                                <div style={{ display: "grid", gridTemplateColumns: activeCameraIds.length === 1 ? "1fr" : "repeat(2, 1fr)", gap: 8, width: "100%" }}>
                                                    {activeCameraIds.map(camId => (
                                                        <div key={camId} onClick={() => setFocusedCamera(camId)} style={{ cursor: "pointer", position: "relative", borderRadius: 8, overflow: "hidden", border: "2px solid transparent", transition: "border-color 0.2s" }} onMouseEnter={e => (e.currentTarget.style.borderColor = "#6366f1")} onMouseLeave={e => (e.currentTarget.style.borderColor = "transparent")}>
                                                            {/* eslint-disable-next-line @next/next/no-img-element */}
                                                            <img src={getVideoFeedUrl(camId)} alt={`Camera ${camId}`} style={{ width: "100%", display: "block", borderRadius: 6 }} />
                                                            <div style={{ position: "absolute", bottom: 0, left: 0, right: 0, padding: "6px 10px", background: "rgba(0,0,0,0.6)", color: "#fff", fontSize: 12, fontWeight: 600 }}>Camera {camId}</div>
                                                        </div>
                                                    ))}
                                                </div>
                                            )
                                        ) : isRunning ? (
                                            // eslint-disable-next-line @next/next/no-img-element
                                            <img src={getVideoFeedUrl()} alt="Live feed" className={styles.videoImg} />
                                        ) : (
                                            <div className="empty-state">
                                                <p>Start an exam session to view the live feed</p>
                                            </div>
                                        )}
                                    </div>
                                </div>

                                {/* Risk Gauge */}
                                <div className="card" style={{ gridArea: "gauge" }}>
                                    <div className="card-header"><h3>Overall Risk Level</h3></div>
                                    <div className={styles.gaugeContainer}>
                                        <svg viewBox="0 0 200 120" className={styles.gaugeSvg}>
                                            <defs>
                                                <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%">
                                                    <stop offset="0%" stopColor="#22c55e" />
                                                    <stop offset="40%" stopColor="#eab308" />
                                                    <stop offset="70%" stopColor="#f97316" />
                                                    <stop offset="100%" stopColor="#ef4444" />
                                                </linearGradient>
                                            </defs>
                                            <path d="M 20 100 A 80 80 0 0 1 180 100" stroke="#1e293b" strokeWidth="14" fill="none" strokeLinecap="round" />
                                            <path d="M 20 100 A 80 80 0 0 1 180 100" stroke="url(#gaugeGrad)" strokeWidth="14" fill="none" strokeLinecap="round" strokeDasharray={`${dashLen} ${totalLen}`} />
                                            <circle cx={needleCx} cy={needleCy} r="6" fill={gaugeColor} />
                                        </svg>
                                        <div className={styles.gaugeValue}>{Math.round(maxRisk * 100)}%</div>
                                        <div className={styles.gaugeLabel} style={{ color: gaugeColor }}>{gaugeSev.toUpperCase()}</div>
                                    </div>
                                </div>

                                {/* Timeline Chart */}
                                <div className="card" style={{ gridArea: "chart" }}>
                                    <div className="card-header"><h3>Risk Timeline</h3></div>
                                    <div style={{ height: "200px" }}>
                                        <Line
                                            data={{
                                                labels: timelineData.map((d) => d.time),
                                                datasets: [{
                                                    label: "Max Risk",
                                                    data: timelineData.map((d) => d.risk),
                                                    borderColor: "#6366f1",
                                                    backgroundColor: "rgba(99,102,241,0.1)",
                                                    borderWidth: 2,
                                                    fill: true,
                                                    tension: 0.4,
                                                    pointRadius: 0,
                                                }],
                                            }}
                                            options={{
                                                responsive: true,
                                                maintainAspectRatio: false,
                                                plugins: { tooltip: { enabled: true } },
                                                scales: {
                                                    x: { ticks: { color: "#64748b", maxTicksLimit: 10, font: { size: 10 } }, grid: { color: "rgba(148,163,184,0.06)" } },
                                                    y: { min: 0, max: 1, ticks: { color: "#64748b", font: { size: 10 }, callback: (v) => `${Number(v) * 100}%` }, grid: { color: "rgba(148,163,184,0.06)" } },
                                                },
                                                animation: { duration: 300 },
                                            }}
                                        />
                                    </div>
                                </div>

                                {/* Student List */}
                                <div className="card" style={{ gridArea: "students" }}>
                                    <div className="card-header">
                                        <h3>Active Students</h3>
                                        <span className="badge">{students.length}</span>
                                    </div>
                                    <div className={styles.studentList}>
                                        {students.length === 0 ? (
                                            <div className="empty-state"><p>No students detected yet</p></div>
                                        ) : (
                                            students.map((s, i) => {
                                                const sev = getSeverity(s.risk_score);
                                                const col = ["#6366f1", "#ec4899", "#14b8a6", "#f59e0b", "#8b5cf6", "#ef4444"][i % 6];
                                                return (
                                                    <div key={s.id} className={styles.studentItem}>
                                                        <div className={styles.studentInfo}>
                                                            <div className={styles.studentAvatar} style={{ background: col }}>{String(s.id).substring(0, 2)}</div>
                                                            <div>
                                                                <div className={styles.studentName}>Student {s.id}</div>
                                                                <div style={{ color: getSeverityColor(sev), fontSize: "0.75rem" }}>{sev}</div>
                                                            </div>
                                                        </div>
                                                        <div style={{ textAlign: "right" }}>
                                                            <div style={{ color: getSeverityColor(sev), fontFamily: "var(--font-mono)", fontWeight: 600 }}>
                                                                {(s.risk_score * 100).toFixed(0)}%
                                                            </div>
                                                            <div className="risk-bar">
                                                                <div className="risk-bar-fill" style={{ width: `${s.risk_score * 100}%`, background: getSeverityColor(sev) }} />
                                                            </div>
                                                        </div>
                                                    </div>
                                                );
                                            })
                                        )}
                                    </div>
                                </div>
                            </div>
                        </div>
                    )}

                    {/* ── Students Panel ── */}
                    {activePanel === "students" && (
                        <div className={styles.panel}>
                            <div className="card">
                                <div className="card-header"><h3>Student Details</h3></div>
                                <div className="table-container">
                                    <table className="data-table">
                                        <thead>
                                            <tr>
                                                <th>ID</th><th>Risk Score</th><th>Severity</th>
                                                <th>Head Pose</th><th>Objects</th><th>Movement</th>
                                                <th>Interaction</th><th>Violations</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {students.length === 0 ? (
                                                <tr><td colSpan={8} className="empty-state">No data available</td></tr>
                                            ) : (
                                                students.map((s) => {
                                                    const sev = getSeverity(s.risk_score);
                                                    const totalV = Object.values(s.violations || {}).reduce((a, b) => a + b, 0);
                                                    return (
                                                        <tr key={s.id}>
                                                            <td><strong>{s.id}</strong></td>
                                                            <td style={{ fontFamily: "var(--font-mono)" }}>{(s.risk_score * 100).toFixed(1)}%</td>
                                                            <td><span className={`severity-badge severity-${sev}`}>{sev}</span></td>
                                                            <td>{((s.components?.head_pose || 0) * 100).toFixed(0)}%</td>
                                                            <td>{((s.components?.object || 0) * 100).toFixed(0)}%</td>
                                                            <td>{((s.components?.movement || 0) * 100).toFixed(0)}%</td>
                                                            <td>{((s.components?.interaction || 0) * 100).toFixed(0)}%</td>
                                                            <td>{totalV}</td>
                                                        </tr>
                                                    );
                                                })
                                            )}
                                        </tbody>
                                    </table>
                                </div>
                            </div>
                        </div>
                    )}

                    {/* ── Upload Video Panel ── */}
                    {activePanel === "upload" && (
                        <div className={styles.panel}>
                            <div className="card">
                                <div className="card-header"><h3>📤 Upload Exam Video</h3></div>
                                <div style={{ padding: "20px" }}>
                                    <p style={{ color: "var(--text-secondary)", marginBottom: 16, fontSize: "0.9rem" }}>
                                        Upload a recorded classroom exam video. The system will process it frame-by-frame,
                                        detect cheating behaviors, and generate a detected video + detailed report.
                                    </p>

                                    <div style={{
                                        border: "2px dashed var(--border)",
                                        borderRadius: "var(--radius-lg)",
                                        padding: "40px",
                                        textAlign: "center",
                                        background: "rgba(99, 102, 241, 0.04)",
                                        cursor: uploading ? "not-allowed" : "pointer",
                                        marginBottom: 20,
                                    }}
                                        onClick={() => !uploading && fileInputRef.current?.click()}
                                    >
                                        <input
                                            ref={fileInputRef}
                                            type="file"
                                            accept="video/mp4,video/avi,video/mov,video/mkv,video/webm"
                                            style={{ display: "none" }}
                                            onChange={handleUpload}
                                            disabled={uploading}
                                        />
                                        <div style={{ fontSize: "2rem", marginBottom: 8 }}>🎬</div>
                                        <div style={{ fontWeight: 600, marginBottom: 4 }}>
                                            {uploading ? "Processing..." : "Click to select a video file"}
                                        </div>
                                        <div style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                                            Supports: MP4, AVI, MOV, MKV, WebM
                                        </div>
                                    </div>

                                    {/* Progress Bar */}
                                    {(uploading || uploadResult) && (
                                        <div style={{ marginBottom: 20 }}>
                                            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6, fontSize: "0.85rem" }}>
                                                <span style={{ color: "var(--text-secondary)" }}>{uploadStatus}</span>
                                                <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>{uploadProgress.toFixed(0)}%</span>
                                            </div>
                                            <div style={{
                                                height: 8,
                                                borderRadius: 4,
                                                background: "rgba(100,116,139,0.15)",
                                                overflow: "hidden",
                                            }}>
                                                <div style={{
                                                    height: "100%",
                                                    width: `${uploadProgress}%`,
                                                    borderRadius: 4,
                                                    background: uploadProgress >= 100 ? "#22c55e" : "#6366f1",
                                                    transition: "width 0.5s ease",
                                                }} />
                                            </div>
                                        </div>
                                    )}

                                    {/* Download Results */}
                                    {uploadResult && (
                                        <div style={{
                                            background: "rgba(34, 197, 94, 0.08)",
                                            border: "1px solid rgba(34, 197, 94, 0.2)",
                                            borderRadius: "var(--radius)",
                                            padding: "16px 20px",
                                        }}>
                                            <div style={{ fontWeight: 600, color: "#22c55e", marginBottom: 12 }}>
                                                ✅ Processing Complete!
                                            </div>
                                            <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
                                                {uploadResult.output_video && (
                                                    <a
                                                        href={getProcessedVideoUrl(uploadResult.output_video)}
                                                        className="btn btn-sm btn-primary"
                                                        download
                                                    >
                                                        🎥 Download Detected Video
                                                    </a>
                                                )}
                                                {uploadResult.pdf_report && (
                                                    <a
                                                        href={getReportDownloadUrl(uploadResult.pdf_report)}
                                                        className="btn btn-sm btn-secondary"
                                                        download
                                                    >
                                                        📄 Download PDF Report
                                                    </a>
                                                )}
                                            </div>
                                        </div>
                                    )}
                                </div>
                            </div>
                        </div>
                    )}


                    {/* ── Seating Map Panel ── */}
                    {activePanel === "seating" && (
                        <div className={styles.panel}>
                            <div className="card">
                                <div className="card-header">
                                    <h3>🪑 Classroom Seating Map</h3>
                                    <span style={{ color: "#94a3b8", fontSize: 12 }}>{students.length} students detected</span>
                                </div>
                                <div style={{ padding: 20, display: "flex", justifyContent: "center" }}>
                                    <SeatingMap
                                        students={students.map(s => ({
                                            id: Number(s.id),
                                            risk_score: s.risk_score,
                                            severity: s.severity,
                                            behavior: s.behavior || "Normal",
                                            bbox: s.bbox,
                                        }))}
                                    />
                                </div>
                            </div>

                            {/* Quick risk summary */}
                            <div className="card" style={{ marginTop: 16 }}>
                                <div className="card-header"><h3>Risk Distribution</h3></div>
                                <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10, padding: 16 }}>
                                    {["normal", "low", "medium", "high"].map(sev => {
                                        const count = students.filter(s => s.severity === sev).length;
                                        return (
                                            <div key={sev} style={{
                                                textAlign: "center", padding: 12, borderRadius: 10,
                                                background: "rgba(15, 23, 42, 0.5)",
                                                border: `1px solid ${getSeverityColor(sev)}30`,
                                            }}>
                                                <div style={{ fontSize: 24, fontWeight: 800, color: getSeverityColor(sev) }}>{count}</div>
                                                <div style={{ fontSize: 11, color: "#94a3b8", textTransform: "capitalize" }}>{sev}</div>
                                            </div>
                                        );
                                    })}
                                </div>
                            </div>
                        </div>
                    )}

                    {/* ── Reports Panel ── */}
                    {activePanel === "reports" && (
                        <div className={styles.panel}>
                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
                                <h3 style={{ margin: 0, fontSize: 18, fontWeight: 700 }}>Detection Reports</h3>
                                <button className="btn btn-sm btn-secondary" onClick={() => getReports().then((r) => setReports(r.reports || []))}>↻ Refresh</button>
                            </div>

                            {reports.length === 0 ? (
                                <div className="card">
                                    <div className="empty-state"><p>No reports generated yet. Stop an exam session to generate a report.</p></div>
                                </div>
                            ) : (
                                <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                                    {reports.map((entry: any, i: number) => (
                                        <div key={i} className="card" style={{ padding: 16, borderRadius: 12, border: "1px solid rgba(255,255,255,0.06)" }}>
                                            {/* Header: Session + Date/Time */}
                                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                                                <div>
                                                    <span style={{ color: "#6366f1", fontWeight: 700, fontSize: 15 }}>🔍 Session: {entry.session_id}</span>
                                                </div>
                                                <button
                                                    className="btn btn-sm"
                                                    style={{ background: "#ef4444", color: "#fff", border: "none", cursor: "pointer", borderRadius: 6, padding: "4px 12px", fontSize: 12 }}
                                                    onClick={async () => {
                                                        if (confirm(`Delete session ${entry.session_id} report?`)) {
                                                            await deleteReport(entry.report_file);
                                                            const rr = await getReports();
                                                            setReports(rr.reports || []);
                                                        }
                                                    }}
                                                >🗑 Delete</button>
                                            </div>

                                            {/* Date/Time/Day */}
                                            <div style={{ display: "flex", gap: 20, marginBottom: 14, fontSize: 13, color: "#94a3b8" }}>
                                                <span>📅 {entry.date}</span>
                                                <span>🕐 {entry.time}</span>
                                                <span>📆 {entry.day}</span>
                                            </div>

                                            {/* Action buttons */}
                                            <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                                                {entry.video_file && (
                                                    <a
                                                        href={getProcessedVideoUrl(entry.video_file)}
                                                        className="btn btn-sm"
                                                        style={{ background: "#6366f1", color: "#fff", textDecoration: "none", borderRadius: 8, padding: "6px 14px", fontSize: 13 }}
                                                        download
                                                    >🎬 Download Detected Video</a>
                                                )}
                                                <a
                                                    href={getReportDownloadUrl(entry.report_file)}
                                                    className="btn btn-sm"
                                                    style={{ background: "#22c55e", color: "#fff", textDecoration: "none", borderRadius: 8, padding: "6px 14px", fontSize: 13 }}
                                                    download
                                                >📝 Download Report</a>
                                                <a
                                                    href={getReportDownloadUrl(entry.report_file.replace(".txt", ".pdf"))}
                                                    className="btn btn-sm"
                                                    style={{ background: "#ec4899", color: "#fff", textDecoration: "none", borderRadius: 8, padding: "6px 14px", fontSize: 13 }}
                                                    download
                                                >📊 Download PDF</a>
                                            </div>
                                        </div>
                                    ))}
                                </div>
                            )}
                        </div>
                    )}
                </main>
            </div>

            {/* ── WebSocket Alert Toast Overlay ── */}
            <div style={{
                position: "fixed", top: 20, right: 20, zIndex: 9999,
                display: "flex", flexDirection: "column", gap: 8,
                maxHeight: "60vh", overflow: "hidden",
                pointerEvents: "none",
            }}>
                {alerts.map(alert => (
                    <div key={alert.id} style={{
                        padding: "12px 18px", borderRadius: 12, minWidth: 320,
                        background: alert.severity === "high" ? "rgba(239, 68, 68, 0.95)" :
                            alert.severity === "medium" ? "rgba(249, 115, 22, 0.95)" :
                                "rgba(234, 179, 8, 0.95)",
                        color: "#fff", fontWeight: 600, fontSize: 13,
                        backdropFilter: "blur(10px)",
                        boxShadow: "0 8px 32px rgba(0, 0, 0, 0.3)",
                        border: "1px solid rgba(255, 255, 255, 0.15)",
                        animation: "slideIn 0.3s ease-out",
                        pointerEvents: "auto",
                    }}>
                        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                            <span>⚠️ RISK ALERT</span>
                            <span style={{ fontSize: 11, opacity: 0.8 }}>{alert.timestamp}</span>
                        </div>
                        <div style={{ fontSize: 12, fontWeight: 400, opacity: 0.9 }}>
                            Student {alert.student_id} — {(alert.risk_score * 100).toFixed(0)}% risk — {alert.behavior}
                        </div>
                    </div>
                ))}
            </div>

            <style>{`
                @keyframes slideIn {
                    from { transform: translateX(100%); opacity: 0; }
                    to { transform: translateX(0); opacity: 1; }
                }
            `}</style>
        </AuthGuard>
    );
}
