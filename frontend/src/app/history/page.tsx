"use client";

import { useState, useEffect, useCallback } from "react";
import Navbar from "@/components/Navbar";
import AuthGuard from "@/components/AuthGuard";
import { getHistory, getHistoryDetail, deleteSession, getReportDownloadUrl } from "@/lib/api";
import type { ExamSession, ReportData } from "@/types";
import styles from "./history.module.css";

function getSeverityColor(risk: string) {
    const map: Record<string, string> = { normal: "#22c55e", low: "#eab308", medium: "#f97316", high: "#ef4444" };
    return map[risk] || "#94a3b8";
}

function formatDate(iso: string) {
    const d = new Date(iso);
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" }) +
        " " + d.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
}

function formatDuration(sec: number) {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}m ${s}s`;
}

export default function HistoryPage() {
    const [sessions, setSessions] = useState<ExamSession[]>([]);
    const [loading, setLoading] = useState(true);
    const [expandedId, setExpandedId] = useState<string | null>(null);
    const [reportData, setReportData] = useState<ReportData | null>(null);
    const [reportLoading, setReportLoading] = useState(false);

    const fetchSessions = useCallback(async () => {
        try {
            setLoading(true);
            const data = await getHistory();
            setSessions(data.sessions || []);
        } catch {
            // server might be down
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => {
        fetchSessions();
    }, [fetchSessions]);

    const handleExpand = async (sessionId: string) => {
        if (expandedId === sessionId) {
            setExpandedId(null);
            setReportData(null);
            return;
        }
        setExpandedId(sessionId);
        setReportLoading(true);
        try {
            const data = await getHistoryDetail(sessionId);
            setReportData(data.report_data || null);
        } catch {
            setReportData(null);
        } finally {
            setReportLoading(false);
        }
    };

    const handleDelete = async (sessionId: string) => {
        if (!confirm(`Delete session ${sessionId}? This will also delete associated reports and videos.`)) return;
        try {
            await deleteSession(sessionId);
            setSessions((prev) => prev.filter((s) => s.session_id !== sessionId));
            if (expandedId === sessionId) {
                setExpandedId(null);
                setReportData(null);
            }
        } catch {
            alert("Failed to delete session");
        }
    };

    return (
        <AuthGuard>
            <Navbar />
            <div className={styles.container}>
                <div className={styles.header}>
                    <div>
                        <h1 className={styles.title}>
                            Session <span className="gradient-text">History</span>
                        </h1>
                        <p className={styles.subtitle}>Browse past exam proctoring sessions and reports</p>
                    </div>
                    <button className="btn btn-secondary" onClick={fetchSessions}>↻ Refresh</button>
                </div>

                {loading ? (
                    <div className="empty-state"><p>Loading sessions...</p></div>
                ) : sessions.length === 0 ? (
                    <div className={styles.emptyCard}>
                        <div className={styles.emptyIcon}>📋</div>
                        <h3>No sessions yet</h3>
                        <p>Start a proctoring session from the Dashboard to see history here.</p>
                    </div>
                ) : (
                    <div className={styles.sessionsList}>
                        {sessions.map((session) => (
                            <div key={session.session_id} className={styles.sessionCard}>
                                <div className={styles.sessionMain} onClick={() => handleExpand(session.session_id)}>
                                    <div className={styles.sessionLeft}>
                                        <div className={styles.sessionIcon} style={{ borderColor: getSeverityColor(session.overall_risk) }}>
                                            {session.status === "completed" ? "✓" : "●"}
                                        </div>
                                        <div>
                                            <div className={styles.sessionId}>Session {session.session_id}</div>
                                            <div className={styles.sessionDate}>{formatDate(session.started_at)}</div>
                                        </div>
                                    </div>

                                    <div className={styles.sessionMeta}>
                                        <div className={styles.metaItem}>
                                            <span className={styles.metaValue}>{formatDuration(session.duration)}</span>
                                            <span className={styles.metaLabel}>Duration</span>
                                        </div>
                                        <div className={styles.metaItem}>
                                            <span className={styles.metaValue}>{session.total_students}</span>
                                            <span className={styles.metaLabel}>Students</span>
                                        </div>
                                        <div className={styles.metaItem}>
                                            <span className={styles.metaValue}>{session.flagged_students}</span>
                                            <span className={styles.metaLabel}>Flagged</span>
                                        </div>
                                        <div className={styles.metaItem}>
                                            <span className={`severity-badge severity-${session.overall_risk}`}>{session.overall_risk}</span>
                                            <span className={styles.metaLabel}>Risk</span>
                                        </div>
                                    </div>

                                    <div className={styles.sessionActions}>
                                        <button className="btn btn-sm btn-danger" onClick={(e) => { e.stopPropagation(); handleDelete(session.session_id); }}>🗑</button>
                                        <span className={styles.expandArrow}>{expandedId === session.session_id ? "▲" : "▼"}</span>
                                    </div>
                                </div>

                                {expandedId === session.session_id && (
                                    <div className={styles.sessionDetail}>
                                        {reportLoading ? (
                                            <div className="empty-state"><p>Loading report...</p></div>
                                        ) : !reportData ? (
                                            <div className="empty-state"><p>No report data available for this session.</p></div>
                                        ) : (
                                            <div className={styles.reportGrid}>
                                                {/* Session info */}
                                                <div className={styles.reportSection}>
                                                    <h4>Session Info</h4>
                                                    <div className={styles.infoGrid}>
                                                        <div><span className={styles.infoLabel}>Report ID</span><span>{reportData.report_id}</span></div>
                                                        <div><span className={styles.infoLabel}>Generated</span><span>{formatDate(reportData.generated_at)}</span></div>
                                                        <div><span className={styles.infoLabel}>Frames</span><span>{reportData.exam_session.total_frames_processed}</span></div>
                                                        <div><span className={styles.infoLabel}>Avg FPS</span><span>{reportData.exam_session.average_fps}</span></div>
                                                    </div>
                                                </div>

                                                {/* Students */}
                                                {reportData.students.map((student, i) => (
                                                    <div key={i} className={styles.reportSection}>
                                                        <h4>Student {student.student_id}</h4>
                                                        <div className={styles.studentReport}>
                                                            <div className={styles.riskBar}>
                                                                <div className={styles.riskBarLabel}>Risk: {student.risk_assessment.risk_percentage}%</div>
                                                                <div className="risk-bar" style={{ height: 6 }}>
                                                                    <div className="risk-bar-fill" style={{ width: `${student.risk_assessment.risk_percentage}%`, background: getSeverityColor(student.risk_assessment.severity_level) }} />
                                                                </div>
                                                            </div>
                                                            <span className={`severity-badge severity-${student.risk_assessment.severity_level}`}>
                                                                {student.risk_assessment.severity_level}
                                                            </span>
                                                            <div className={styles.violations}>
                                                                <span>Total violations: {student.violations.total_count}</span>
                                                            </div>
                                                        </div>
                                                    </div>
                                                ))}

                                                {/* Downloads */}
                                                {session.reports.length > 0 && (
                                                    <div className={styles.reportSection}>
                                                        <h4>Downloads</h4>
                                                        {session.reports.map((r) => (
                                                            <a key={r.id} href={getReportDownloadUrl(`report_${session.session_id}.pdf`)} className="btn btn-sm btn-secondary" download>⬇ Download PDF Report</a>
                                                        ))}
                                                    </div>
                                                )}
                                            </div>
                                        )}
                                    </div>
                                )}
                            </div>
                        ))}
                    </div>
                )}
            </div>
        </AuthGuard>
    );
}
