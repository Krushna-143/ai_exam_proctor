// Configurable backend URL: defaults to local proxy, or set NEXT_PUBLIC_BACKEND_URL for Colab
const REMOTE_BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL || "";
const API_BASE = REMOTE_BACKEND ? `${REMOTE_BACKEND}/api` : "/api";
const BACKEND_DIRECT = REMOTE_BACKEND ? `${REMOTE_BACKEND}/api` : "http://localhost:5001/api";

// ─── Auth helpers ───────────────────────────────────────────
function getToken(): string | null {
    if (typeof window === "undefined") return null;
    return localStorage.getItem("token");
}

// Base headers needed for all requests (includes ngrok bypass for Colab)
function baseHeaders(): Record<string, string> {
    return REMOTE_BACKEND ? { "ngrok-skip-browser-warning": "true" } : {};
}

function authHeaders(): Record<string, string> {
    const token = getToken();
    const headers = baseHeaders();
    if (token) headers["Authorization"] = `Bearer ${token}`;
    return headers;
}

export async function sendOtp(username: string, email: string, password: string, name: string, role: string = "teacher") {
    const res = await fetch(`${API_BASE}/auth/send-otp`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...baseHeaders() },
        body: JSON.stringify({ username, email, password, name, role }),
    });
    return res.json();
}

export async function verifyOtp(email: string, otp: string) {
    const res = await fetch(`${API_BASE}/auth/verify-otp`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...baseHeaders() },
        body: JSON.stringify({ email, otp }),
    });
    const data = await res.json();
    if (data.token) localStorage.setItem("token", data.token);
    return data;
}

// Keep for backward compat
export async function signup(username: string, email: string, password: string, name: string, role: string = "teacher") {
    return sendOtp(username, email, password, name, role);
}

export async function login(username: string, password: string) {
    const res = await fetch(`${API_BASE}/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...baseHeaders() },
        body: JSON.stringify({ username, password }),
    });
    const data = await res.json();
    if (data.token) localStorage.setItem("token", data.token);
    return data;
}

export async function getMe() {
    const res = await fetch(`${API_BASE}/auth/me`, {
        headers: { ...authHeaders() },
    });
    return res.json();
}

export function logout() {
    localStorage.removeItem("token");
}

export function isAuthenticated(): boolean {
    return !!getToken();
}

// ─── Exam API ───────────────────────────────────────────────
export async function startExam(camera: number = 0) {
    const res = await fetch(`${API_BASE}/start_exam`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ camera }),
    });
    return res.json();
}

export async function stopExam() {
    const res = await fetch(`${API_BASE}/stop_exam`, { method: "POST", headers: authHeaders() });
    return res.json();
}

export async function getLiveStats() {
    const res = await fetch(`${API_BASE}/get_live_stats`, { headers: authHeaders() });
    return res.json();
}

export async function getReports() {
    const res = await fetch(`${API_BASE}/get_report`, { headers: authHeaders() });
    return res.json();
}

export async function getHistory() {
    const res = await fetch(`${API_BASE}/history`, { headers: authHeaders() });
    return res.json();
}

export async function getHistoryDetail(sessionId: string) {
    const res = await fetch(`${API_BASE}/history/${sessionId}`, { headers: authHeaders() });
    return res.json();
}

export async function deleteSession(sessionId: string) {
    const res = await fetch(`${API_BASE}/history/${sessionId}`, {
        method: "DELETE", headers: authHeaders(),
    });
    return res.json();
}

export async function uploadVideo(file: File) {
    const formData = new FormData();
    formData.append("video", file);
    const res = await fetch(`${API_BASE}/upload_video`, {
        method: "POST",
        body: formData,
        headers: authHeaders(),
    });
    return res.json();
}

export async function getUploadStatus(sessionId: string) {
    const res = await fetch(`${API_BASE}/upload_status/${sessionId}`, { headers: authHeaders() });
    return res.json();
}

export function getVideoFeedUrl(cameraId?: number) {
    if (cameraId !== undefined) {
        return `${API_BASE}/video_feed/${cameraId}`;
    }
    return `${API_BASE}/video_feed`;
}

export function getReportDownloadUrl(filename: string) {
    return `${BACKEND_DIRECT}/reports/${filename}`;
}

export function getProcessedVideoUrl(filename: string) {
    return `${BACKEND_DIRECT}/download_processed/${filename}`;
}

export async function deleteReport(filename: string) {
    const res = await fetch(`${BACKEND_DIRECT}/reports/${filename}`, {
        method: "DELETE", headers: authHeaders(),
    });
    return res.json();
}

// ─── Camera Management API ──────────────────────────────────

export async function getCameras() {
    const res = await fetch(`${API_BASE}/cameras`, { headers: authHeaders() });
    return res.json();
}

export async function addCamera(data: { name: string; source_type: string; source_url: string; is_active?: boolean }) {
    const res = await fetch(`${API_BASE}/cameras`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify(data),
    });
    return res.json();
}

export async function updateCamera(id: number, data: Partial<{ name: string; source_type: string; source_url: string; is_active: boolean }>) {
    const res = await fetch(`${API_BASE}/cameras/${id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify(data),
    });
    return res.json();
}

export async function deleteCamera(id: number) {
    const res = await fetch(`${API_BASE}/cameras/${id}`, {
        method: "DELETE", headers: authHeaders(),
    });
    return res.json();
}

export async function testCamera(id: number) {
    const res = await fetch(`${API_BASE}/cameras/${id}/test`, {
        method: "POST", headers: authHeaders(),
    });
    return res.json();
}

export async function getActiveCameras() {
    const res = await fetch(`${API_BASE}/active_cameras`, { headers: authHeaders() });
    return res.json();
}
