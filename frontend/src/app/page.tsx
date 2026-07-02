import Navbar from "@/components/Navbar";
import Link from "next/link";
import styles from "./page.module.css";

export default function HomePage() {
  return (
    <>
      <Navbar />

      {/* ───── Hero Section ───── */}
      <section className={styles.hero}>
        <div className={styles.heroContent}>
          <div className={styles.heroBadge}>🔬 AI-Powered Detection Engine</div>
          <h1 className={styles.heroTitle}>
            Real-Time <span className="gradient-text">Cheating Detection</span>
            <br />for Exam Proctoring
          </h1>
          <p className={styles.heroSubtitle}>
            Monitor examinations using a single camera with advanced computer vision.
            Detect head movements, prohibited objects, and suspicious interactions in real-time.
          </p>
          <div className={styles.heroActions}>
            <Link href="/login" className="btn btn-primary">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4" />
                <polyline points="10 17 15 12 10 7" />
                <line x1="15" y1="12" x2="3" y2="12" />
              </svg>
              Login
            </Link>
            <Link href="/login" className="btn btn-secondary">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" />
                <circle cx="8.5" cy="7" r="4" />
                <line x1="20" y1="8" x2="20" y2="14" />
                <line x1="23" y1="11" x2="17" y2="11" />
              </svg>
              Sign Up
            </Link>
            <Link href="/dashboard" className="btn btn-secondary">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="3" y="3" width="7" height="7" />
                <rect x="14" y="3" width="7" height="7" />
                <rect x="3" y="14" width="7" height="7" />
                <rect x="14" y="14" width="7" height="7" />
              </svg>
              Dashboard
            </Link>
          </div>
          <div className={styles.heroStats}>
            <div className={styles.statItem}>
              <span className={styles.statValue}>30+</span>
              <span className={styles.statLabel}>FPS Processing</span>
            </div>
            <div className={styles.statItem}>
              <span className={styles.statValue}>1080p</span>
              <span className={styles.statLabel}>Video Support</span>
            </div>
            <div className={styles.statItem}>
              <span className={styles.statValue}>4</span>
              <span className={styles.statLabel}>Detection Modes</span>
            </div>
            <div className={styles.statItem}>
              <span className={styles.statValue}>0–1.0</span>
              <span className={styles.statLabel}>Risk Scoring</span>
            </div>
          </div>
        </div>
      </section>

      {/* ───── Features ───── */}
      <section className={styles.features}>
        <div className={styles.sectionHeader}>
          <h2>Detection <span className="gradient-text">Capabilities</span></h2>
          <p>Multi-modal AI analysis for comprehensive exam monitoring</p>
        </div>
        <div className={styles.featuresGrid}>
          {[
            { icon: "👤", title: "Head Pose Analysis", desc: "MediaPipe Face Mesh tracks yaw, pitch, and roll angles to detect when students look away.", tags: ["MediaPipe", "6DoF Tracking"], color: "#6366f1" },
            { icon: "📱", title: "Object Detection", desc: "YOLOv8 deep learning model identifies phones, books, and other prohibited materials.", tags: ["YOLOv8", "Real-time"], color: "#ec4899" },
            { icon: "👥", title: "Multi-Student Tracking", desc: "Deep SORT assigns persistent IDs to each student, tracking movements across frames.", tags: ["Deep SORT", "Multi-Target"], color: "#14b8a6" },
            { icon: "📊", title: "Risk Scoring Engine", desc: "Weighted composite formula combines all signals into a 0.0–1.0 risk score.", tags: ["Weighted Score", "4 Levels"], color: "#f59e0b" },
          ].map((f, i) => (
            <div key={i} className={styles.featureCard}>
              <div className={styles.featureIcon} style={{ background: `${f.color}15`, color: f.color }}>{f.icon}</div>
              <h3>{f.title}</h3>
              <p>{f.desc}</p>
              <div className={styles.featureTags}>
                {f.tags.map((t, j) => <span key={j} className="tag">{t}</span>)}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ───── How It Works ───── */}
      <section className={styles.howItWorks}>
        <div className={styles.sectionHeader}>
          <h2>How It <span className="gradient-text">Works</span></h2>
          <p>Four-stage AI pipeline processes each video frame</p>
        </div>
        <div className={styles.pipeline}>
          {[
            { num: "01", title: "Capture", desc: "Single camera captures at 30 FPS. Supports webcam, uploaded video, or IP camera." },
            { num: "02", title: "Detect", desc: "MediaPipe + YOLOv8 simultaneously detect head pose and prohibited objects." },
            { num: "03", title: "Track & Score", desc: "Deep SORT tracks students; risk engine computes weighted scores." },
            { num: "04", title: "Report", desc: "JSON reports with per-student timelines, violations, and risk percentages." },
          ].map((step, i) => (
            <div key={i} className={styles.pipelineItem}>
              {i > 0 && <div className={styles.pipelineConnector}>→</div>}
              <div className={styles.pipelineStep}>
                <div className={styles.stepNumber}>{step.num}</div>
                <h3>{step.title}</h3>
                <p>{step.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ───── Footer ───── */}
      <footer className={styles.footer}>
        <p>AI-Powered Classroom Cheating Detection System • Built for Academic Research</p>
      </footer>
    </>
  );
}
