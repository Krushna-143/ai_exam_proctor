// ─── API Response Types ─────────────────────────────────────

export interface Camera {
    id: number;
    name: string;
    source_type: "usb" | "rtsp" | "http";
    source_url: string;
    is_active: boolean;
    created_at: string | null;
}

export interface Student {
    id: number | string;
    risk_score: number;
    severity: string;
    behavior: string;
    bbox?: [number, number, number, number];
    violations: Record<string, number>;
    components: {
        head_pose: number;
        object: number;
        movement: number;
        interaction: number;
    };
    behavior_time?: Record<string, number>;
}

export interface LiveStats {
    status: string;
    session_id: string | null;
    total_students: number;
    students: Student[];
    fps: number;
    frame_count: number;
    duration: number;
}

export interface SessionReport {
    id: number;
    session_id: string;
    file_path: string | null;
    created_at: string;
}

export interface SessionVideo {
    id: number;
    session_id: string;
    filename: string;
    original_name: string;
    file_path: string;
    uploaded_at: string;
}

export interface ExamSession {
    id: number;
    session_id: string;
    started_at: string;
    ended_at: string | null;
    duration: number;
    total_frames: number;
    avg_fps: number;
    total_students: number;
    flagged_students: number;
    overall_risk: string;
    status: string;
    reports: SessionReport[];
    videos: SessionVideo[];
}

export interface HistoryResponse {
    sessions: ExamSession[];
    total: number;
}

export interface ReportData {
    report_id: string;
    generated_at: string;
    exam_session: {
        session_id: string;
        duration_seconds: number;
        total_frames_processed: number;
        average_fps: number;
    };
    summary: {
        total_students_tracked: number;
        students_flagged: number;
        overall_risk_level: string;
    };
    students: Array<{
        student_id: number | string;
        risk_assessment: {
            average_risk_score: number;
            maximum_risk_score: number;
            severity_level: string;
            risk_percentage: number;
        };
        violations: {
            total_count: number;
            breakdown: Record<string, number>;
        };
        timeline: Array<{
            time: number;
            frame: number;
            type: string;
            score: number;
            description: string;
        }>;
        frames_tracked: number;
    }>;
}
