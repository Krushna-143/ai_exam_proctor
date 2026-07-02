"use client";

import { useState, useEffect, useCallback } from "react";
import Navbar from "@/components/Navbar";
import AuthGuard from "@/components/AuthGuard";
import { getCameras, addCamera, updateCamera, deleteCamera, testCamera } from "@/lib/api";
import type { Camera } from "@/types";
import styles from "./settings.module.css";

export default function SettingsPage() {
    const [cameras, setCameras] = useState<Camera[]>([]);
    const [showForm, setShowForm] = useState(false);
    const [editingId, setEditingId] = useState<number | null>(null);
    const [formData, setFormData] = useState({ name: "", source_type: "usb", source_url: "", is_active: true });
    const [testResults, setTestResults] = useState<Record<number, { status: string; message: string }>>({});
    const [loading, setLoading] = useState(false);

    const fetchCameras = useCallback(async () => {
        try {
            const data = await getCameras();
            if (Array.isArray(data)) setCameras(data);
        } catch { /* ignore */ }
    }, []);

    useEffect(() => { fetchCameras(); }, [fetchCameras]);

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault();
        setLoading(true);
        try {
            if (editingId !== null) {
                await updateCamera(editingId, formData);
            } else {
                await addCamera(formData);
            }
            setShowForm(false);
            setEditingId(null);
            setFormData({ name: "", source_type: "usb", source_url: "", is_active: true });
            await fetchCameras();
        } catch { /* ignore */ }
        setLoading(false);
    };

    const handleEdit = (cam: Camera) => {
        setEditingId(cam.id);
        setFormData({ name: cam.name, source_type: cam.source_type, source_url: cam.source_url, is_active: cam.is_active });
        setShowForm(true);
    };

    const handleDelete = async (id: number) => {
        if (!confirm("Delete this camera permanently?")) return;
        await deleteCamera(id);
        await fetchCameras();
    };

    const handleTest = async (id: number) => {
        setTestResults(prev => ({ ...prev, [id]: { status: "testing", message: "Testing..." } }));
        try {
            const result = await testCamera(id);
            setTestResults(prev => ({ ...prev, [id]: result }));
        } catch {
            setTestResults(prev => ({ ...prev, [id]: { status: "error", message: "Connection failed" } }));
        }
    };

    const handleToggle = async (cam: Camera) => {
        await updateCamera(cam.id, { is_active: !cam.is_active });
        await fetchCameras();
    };

    return (
        <AuthGuard>
            <Navbar />
            <main className={styles.main}>
                <div className={styles.container}>
                    <div className={styles.header}>
                        <h1>⚙️ Camera Settings</h1>
                        <button className={styles.addBtn} onClick={() => { setShowForm(true); setEditingId(null); setFormData({ name: "", source_type: "usb", source_url: "", is_active: true }); }}>
                            + Add Camera
                        </button>
                    </div>

                    {/* Camera Form Modal */}
                    {showForm && (
                        <div className={styles.formOverlay}>
                            <form className={styles.form} onSubmit={handleSubmit}>
                                <h2>{editingId ? "Edit Camera" : "Add Camera"}</h2>
                                <label>
                                    Camera Name
                                    <input type="text" value={formData.name} onChange={e => setFormData({ ...formData, name: e.target.value })} placeholder="e.g. Front Camera" required />
                                </label>
                                <label>
                                    Source Type
                                    <select value={formData.source_type} onChange={e => setFormData({ ...formData, source_type: e.target.value })}>
                                        <option value="usb">USB Camera</option>
                                        <option value="rtsp">IP Camera (RTSP)</option>
                                        <option value="http">IP Camera (HTTP)</option>
                                    </select>
                                </label>
                                <label>
                                    Source URL / Index
                                    <input type="text" value={formData.source_url} onChange={e => setFormData({ ...formData, source_url: e.target.value })} placeholder={formData.source_type === "usb" ? "0" : "rtsp://192.168.1.100/stream"} required />
                                </label>
                                <div className={styles.formActions}>
                                    <button type="button" className={styles.cancelBtn} onClick={() => { setShowForm(false); setEditingId(null); }}>Cancel</button>
                                    <button type="submit" className={styles.saveBtn} disabled={loading}>{loading ? "Saving..." : "Save"}</button>
                                </div>
                            </form>
                        </div>
                    )}

                    {/* Camera List */}
                    {cameras.length === 0 ? (
                        <div className={styles.empty}>
                            <p>No cameras configured yet.</p>
                            <p>Click &quot;+ Add Camera&quot; to get started.</p>
                        </div>
                    ) : (
                        <div className={styles.cameraList}>
                            {cameras.map(cam => (
                                <div key={cam.id} className={`${styles.cameraCard} ${!cam.is_active ? styles.inactive : ""}`}>
                                    <div className={styles.cameraInfo}>
                                        <div className={styles.cameraIcon}>📷</div>
                                        <div>
                                            <h3>{cam.name}</h3>
                                            <span className={styles.sourceTag}>
                                                {cam.source_type.toUpperCase()} | {cam.source_url}
                                            </span>
                                        </div>
                                        <span className={`${styles.statusBadge} ${cam.is_active ? styles.active : styles.disabled}`}>
                                            {cam.is_active ? "🟢 Active" : "🔴 Disabled"}
                                        </span>
                                    </div>
                                    <div className={styles.cameraActions}>
                                        <button className={styles.editBtn} onClick={() => handleEdit(cam)}>Edit</button>
                                        <button className={styles.testBtn} onClick={() => handleTest(cam.id)}>Test</button>
                                        <button className={styles.toggleBtn} onClick={() => handleToggle(cam)}>
                                            {cam.is_active ? "Disable" : "Enable"}
                                        </button>
                                        <button className={styles.deleteBtn} onClick={() => handleDelete(cam.id)}>Delete</button>
                                    </div>
                                    {testResults[cam.id] && (
                                        <div className={`${styles.testResult} ${testResults[cam.id].status === "ok" ? styles.testOk : styles.testFail}`}>
                                            {testResults[cam.id].status === "ok" ? "✅" : testResults[cam.id].status === "testing" ? "⏳" : "❌"} {testResults[cam.id].message}
                                        </div>
                                    )}
                                </div>
                            ))}
                        </div>
                    )}
                </div>
            </main>
        </AuthGuard>
    );
}
