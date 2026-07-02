"""
Report Generator
Produces human-readable text reports and JSON reports for exam proctoring sessions.
Includes per-student behavioral time breakdowns.
"""

import json
import os
import time
from datetime import datetime


class ReportGenerator:
    """
    Generates per-student and full-session reports in both
    human-readable text and structured JSON formats.
    """

    def __init__(self, output_dir: str | None = None):
        if output_dir is None:
            from backend.config import REPORTS_DIR
            output_dir = REPORTS_DIR
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_session_report(
        self,
        session_id: str,
        student_summaries: list[dict],
        total_frames: int,
        fps: float,
        exam_duration: float,
        behavior_time: dict | None = None,
        evidence_files: list | None = None,
    ) -> dict:
        """
        Build a complete session report and save as both .txt and .pdf.

        Args:
            behavior_time: {student_id: {normal_sitting, phone_usage, looking_around, leaning_to_copy}} in seconds
            evidence_files: list of evidence capture metadata dicts
        """
        if behavior_time is None:
            behavior_time = {}
        if evidence_files is None:
            evidence_files = []

        report = {
            "report_id": f"RPT-{session_id}",
            "generated_at": datetime.now().isoformat(),
            "exam_session": {
                "session_id": session_id,
                "duration_seconds": round(exam_duration, 2),
                "total_frames_processed": total_frames,
                "average_fps": round(fps, 2),
            },
            "summary": {
                "total_students_tracked": len(student_summaries),
                "students_flagged": sum(
                    1 for s in student_summaries if s.get("avg_risk", 0) > 0.4
                ),
                "overall_risk_level": self._overall_risk(student_summaries),
            },
            "students": [],
        }

        # Compute behavior-time-based risk for the final report
        from backend.scoring.risk_scorer import RiskScorer
        temp_scorer = RiskScorer()
        behavior_time_risks = temp_scorer.compute_behavior_time_risk(
            behavior_time, exam_duration
        )

        for summary in student_summaries:
            sid = summary.get("student_id", "unknown")
            bt = behavior_time.get(sid, {})
            bt_risk = behavior_time_risks.get(sid, summary.get("avg_risk", 0))
            student_report = self._build_student_report(
                summary, exam_duration, bt, bt_risk
            )
            report["students"].append(student_report)

        # Save human-readable text report only (no JSON)
        txt_filename = f"report_{session_id}.txt"
        txt_filepath = os.path.join(self.output_dir, txt_filename)
        txt_content = self._generate_text_report(report, behavior_time)
        with open(txt_filepath, "w") as f:
            f.write(txt_content)

        # Generate PDF report
        pdf_filename = f"report_{session_id}.pdf"
        pdf_filepath = os.path.join(self.output_dir, pdf_filename)
        try:
            from backend.reports.pdf_generator import generate_pdf_report
            generate_pdf_report(report, evidence_files, pdf_filepath, behavior_time)
            report["_pdf_report"] = pdf_filepath
            print(f"  ✅ PDF report saved: {pdf_filepath}")
        except Exception as e:
            import traceback
            print(f"  ⚠️  PDF generation failed: {e}")
            traceback.print_exc()
            report["_pdf_report"] = None

        report["_saved_to"] = txt_filepath
        report["_text_report"] = txt_filepath
        return report

    def _build_student_report(
        self, summary: dict, exam_duration: float, behavior: dict,
        behavior_time_risk: float = 0.0,
    ) -> dict:
        """Build per-student section of the report."""
        events = summary.get("events", [])

        # Build timeline
        timeline = []
        for event in events:
            timeline.append({
                "time": round(event.get("timestamp", 0), 2),
                "frame": event.get("frame", 0),
                "type": event.get("type", "unknown"),
                "score": event.get("score", 0),
                "description": self._event_description(event),
            })

        # Compute per-violation breakdown
        violations = summary.get("violations", {})
        total_violations = sum(violations.values())

        # Use behavior-time risk as the primary risk for the report
        avg_risk = behavior_time_risk if behavior_time_risk > 0 else summary.get("avg_risk", 0)

        severity = "normal"
        if avg_risk >= 0.8:
            severity = "high"
        elif avg_risk >= 0.6:
            severity = "medium"
        elif avg_risk >= 0.4:
            severity = "low"

        return {
            "student_id": summary.get("student_id", "unknown"),
            "risk_assessment": {
                "average_risk_score": round(avg_risk, 4),
                "maximum_risk_score": summary.get("max_risk", 0),
                "severity_level": severity,
                "risk_percentage": round(avg_risk * 100, 1),
            },
            "behavior_times": {
                "normal_sitting_sec": round(behavior.get("normal_sitting", 0), 1),
                "phone_usage_sec": round(behavior.get("phone_usage", 0), 1),
                "book_usage_sec": round(behavior.get("book_usage", 0), 1),
                "looking_around_sec": round(behavior.get("looking_around", 0), 1),
                "leaning_to_copy_sec": round(behavior.get("leaning_to_copy", 0), 1),
                "looking_down_extreme_sec": round(behavior.get("looking_down_extreme", 0), 1),
                "cheating_time_sec": round(
                    behavior.get("phone_usage", 0)
                    + behavior.get("book_usage", 0)
                    + behavior.get("leaning_to_copy", 0)
                    + behavior.get("looking_down_extreme", 0), 1
                ),
            },
            "violations": {
                "total_count": total_violations,
                "breakdown": violations,
            },
            "timeline": timeline[:50],
            "frames_tracked": summary.get("total_frames", 0),
        }

    def _generate_text_report(self, report: dict, behavior_time: dict) -> str:
        """Generate a human-readable text report."""

        lines = []
        lines.append("=" * 70)
        lines.append("   AI EXAM PROCTOR — SESSION REPORT")
        lines.append("=" * 70)
        lines.append("")

        exam = report["exam_session"]
        summary = report["summary"]

        # Session Info
        lines.append(f"Report ID       : {report['report_id']}")
        lines.append(f"Generated       : {report['generated_at']}")
        lines.append(f"Session ID      : {exam['session_id']}")
        lines.append(f"Duration        : {self._fmt_duration(exam['duration_seconds'])}")
        lines.append(f"Frames Processed: {exam['total_frames_processed']}")
        lines.append(f"Average FPS     : {exam['average_fps']}")
        lines.append("")

        # Summary
        lines.append("-" * 70)
        lines.append("  SUMMARY")
        lines.append("-" * 70)
        lines.append(f"Total Students Tracked : {summary['total_students_tracked']}")
        lines.append(f"Students Flagged       : {summary['students_flagged']}")
        lines.append(f"Overall Risk Level     : {summary['overall_risk_level'].upper()}")
        lines.append("")

        # Per-Student Reports
        for i, student in enumerate(report.get("students", []), 1):
            sid = student["student_id"]
            risk = student["risk_assessment"]
            bt = student.get("behavior_times", {})
            violations = student["violations"]

            lines.append("=" * 70)
            lines.append(f"  STUDENT {i} (ID: {sid})")
            lines.append("=" * 70)
            lines.append("")

            # Risk Assessment
            lines.append(f"  Risk Percentage : {risk['risk_percentage']}%")
            lines.append(f"  Max Risk        : {round(risk['maximum_risk_score'] * 100, 1)}%")
            lines.append(f"  Severity        : {risk['severity_level'].upper()}")
            lines.append("")

            # Behavioral Time Breakdown
            lines.append("  BEHAVIOR TIME BREAKDOWN:")
            lines.append(f"    Normal Sitting     : {self._fmt_duration(bt.get('normal_sitting_sec', 0))}")
            lines.append(f"    Phone Usage        : {self._fmt_duration(bt.get('phone_usage_sec', 0))}")
            lines.append(f"    Book Usage         : {self._fmt_duration(bt.get('book_usage_sec', 0))}")
            lines.append(f"    Looking Around     : {self._fmt_duration(bt.get('looking_around_sec', 0))}")
            lines.append(f"    Leaning to Copy    : {self._fmt_duration(bt.get('leaning_to_copy_sec', 0))}")
            lines.append(f"    Looking Down Extr  : {self._fmt_duration(bt.get('looking_down_extreme_sec', 0))}")
            lines.append(f"    Cheating Time      : {self._fmt_duration(bt.get('cheating_time_sec', 0))}")
            lines.append(f"                         (phone + book + leaning + down_extreme)")
            lines.append("")

            # Violations
            total_v = violations["total_count"]
            lines.append(f"  VIOLATIONS (Total: {total_v}):")
            for vtype, vcount in violations["breakdown"].items():
                label = vtype.replace("_", " ").title()
                lines.append(f"    {label:20s}: {vcount}")
            lines.append("")

            # Top timeline events
            events = student.get("timeline", [])
            if events:
                lines.append(f"  RECENT INCIDENTS (showing up to 10):")
                for evt in events[:10]:
                    t = self._fmt_duration(evt.get("time", 0))
                    lines.append(f"    [{t}] {evt.get('description', '')}")
                lines.append("")

        lines.append("=" * 70)
        lines.append("  END OF REPORT")
        lines.append("=" * 70)
        lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _fmt_duration(seconds: float) -> str:
        """Format seconds into human-readable string."""
        seconds = max(0, seconds)
        if seconds < 60:
            return f"{seconds:.1f} sec"
        mins = int(seconds) // 60
        secs = seconds % 60
        return f"{mins}m {secs:.0f}s"

    @staticmethod
    def _event_description(event: dict) -> str:
        etype = event.get("type", "unknown")
        score = event.get("score", 0)
        descriptions = {
            "head_pose":   f"Suspicious head movement detected (score: {score:.2f})",
            "object":      f"Prohibited object detected (score: {score:.2f})",
            "movement":    f"Excessive body movement (score: {score:.2f})",
            "interaction": f"Student interaction detected (score: {score:.2f})",
        }
        return descriptions.get(etype, f"Suspicious activity (score: {score:.2f})")

    @staticmethod
    def _overall_risk(summaries: list[dict]) -> str:
        if not summaries:
            return "normal"
        max_avg = max(s.get("avg_risk", 0) for s in summaries)
        if max_avg >= 0.8:
            return "high"
        elif max_avg >= 0.6:
            return "medium"
        elif max_avg >= 0.4:
            return "low"
        return "normal"

    def list_reports(self) -> list[str]:
        """List all generated report files (.txt only)."""
        files = []
        for f in os.listdir(self.output_dir):
            if f.endswith(".txt"):
                files.append(os.path.join(self.output_dir, f))
        return sorted(files)
