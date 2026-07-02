"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { login, sendOtp, verifyOtp } from "@/lib/api";

export default function LoginPage() {
    const router = useRouter();
    const [isLogin, setIsLogin] = useState(true);
    const [form, setForm] = useState({
        username: "", email: "", password: "", name: "", role: "teacher",
    });
    const [error, setError] = useState("");
    const [success, setSuccess] = useState("");
    const [loading, setLoading] = useState(false);

    // OTP state
    const [otpStep, setOtpStep] = useState(false);
    const [otpEmail, setOtpEmail] = useState("");
    const [otp, setOtp] = useState("");

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault();
        setError("");
        setSuccess("");
        setLoading(true);

        try {
            if (isLogin) {
                const result = await login(form.username, form.password);
                if (result.error) { setError(result.error); return; }
                router.push("/dashboard");
            } else {
                // Step 1: Send OTP
                const result = await sendOtp(form.username, form.email, form.password, form.name, form.role);
                if (result.error) { setError(result.error); return; }
                setOtpEmail(result.email || form.email);
                setOtpStep(true);
                if (result.otp) {
                    // Email not configured — show OTP directly
                    setOtp(result.otp);
                    setSuccess(`Your verification code is: ${result.otp}`);
                } else {
                    setSuccess(`OTP sent to ${form.email}. Check your inbox!`);
                }
            }
        } catch {
            setError("Network error. Is the backend running?");
        } finally {
            setLoading(false);
        }
    };

    const handleVerifyOtp = async (e: React.FormEvent) => {
        e.preventDefault();
        setError("");
        setSuccess("");
        setLoading(true);

        try {
            const result = await verifyOtp(otpEmail, otp);
            if (result.error) { setError(result.error); return; }
            setSuccess("Account created successfully!");
            setTimeout(() => router.push("/dashboard"), 500);
        } catch {
            setError("Verification failed. Try again.");
        } finally {
            setLoading(false);
        }
    };

    return (
        <div style={{
            minHeight: "100vh",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            background: "linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%)",
            fontFamily: "'Inter', 'Segoe UI', sans-serif",
        }}>
            <div style={{
                width: 420,
                padding: 40,
                borderRadius: 20,
                background: "rgba(30, 41, 59, 0.8)",
                backdropFilter: "blur(20px)",
                border: "1px solid rgba(99, 102, 241, 0.2)",
                boxShadow: "0 25px 50px rgba(0, 0, 0, 0.4)",
            }}>
                {/* Logo */}
                <div style={{ textAlign: "center", marginBottom: 30 }}>
                    <div style={{
                        width: 60, height: 60, borderRadius: "50%",
                        background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
                        display: "inline-flex", alignItems: "center", justifyContent: "center",
                        fontSize: 28, marginBottom: 12,
                    }}>🛡️</div>
                    <h1 style={{ fontSize: 22, fontWeight: 700, color: "#f1f5f9", margin: 0 }}>AI Exam Proctor</h1>
                    <p style={{ color: "#64748b", fontSize: 13, marginTop: 4 }}>
                        {otpStep ? "Enter verification code" : isLogin ? "Sign in to your account" : "Create a new account"}
                    </p>
                </div>

                {/* OTP Verification Screen */}
                {otpStep ? (
                    <>
                        {success && (
                            <div style={{
                                padding: "10px 14px", borderRadius: 8, marginBottom: 16,
                                background: "rgba(34, 197, 94, 0.15)",
                                color: "#4ade80", fontSize: 13, fontWeight: 500,
                                border: "1px solid rgba(34, 197, 94, 0.3)",
                            }}>✅ {success}</div>
                        )}
                        {error && (
                            <div style={{
                                padding: "10px 14px", borderRadius: 8, marginBottom: 16,
                                background: "rgba(239, 68, 68, 0.15)",
                                color: "#f87171", fontSize: 13, fontWeight: 500,
                                border: "1px solid rgba(239, 68, 68, 0.3)",
                            }}>{error}</div>
                        )}

                        <div style={{
                            textAlign: "center", marginBottom: 20,
                            padding: 16, borderRadius: 12,
                            background: "rgba(99, 102, 241, 0.1)",
                            border: "1px solid rgba(99, 102, 241, 0.2)",
                        }}>
                            <p style={{ color: "#94a3b8", fontSize: 13, margin: 0 }}>
                                We sent a 6-digit code to
                            </p>
                            <p style={{ color: "#818cf8", fontSize: 15, fontWeight: 600, margin: "4px 0 0" }}>
                                {otpEmail}
                            </p>
                        </div>

                        <form onSubmit={handleVerifyOtp} style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                            <input
                                type="text" placeholder="Enter 6-digit OTP" required
                                maxLength={6} value={otp}
                                onChange={e => setOtp(e.target.value.replace(/\D/g, ""))}
                                style={{
                                    ...inputStyle,
                                    textAlign: "center",
                                    fontSize: 24,
                                    letterSpacing: 8,
                                    fontWeight: 700,
                                }}
                            />
                            <button
                                type="submit" disabled={loading || otp.length !== 6}
                                style={{
                                    padding: "12px 0", borderRadius: 10, border: "none",
                                    fontSize: 15, fontWeight: 700, cursor: "pointer",
                                    background: otp.length === 6
                                        ? "linear-gradient(135deg, #6366f1, #8b5cf6)"
                                        : "#475569",
                                    color: "#fff", marginTop: 6,
                                    transition: "all 0.2s",
                                }}
                            >{loading ? "Verifying..." : "Verify & Create Account"}</button>

                            <button
                                type="button"
                                onClick={() => { setOtpStep(false); setOtp(""); setError(""); setSuccess(""); }}
                                style={{
                                    background: "transparent", border: "none",
                                    color: "#64748b", fontSize: 13, cursor: "pointer",
                                    textDecoration: "underline",
                                }}
                            >← Back to signup</button>
                        </form>
                    </>
                ) : (
                    <>
                        {/* Tab toggle */}
                        <div style={{
                            display: "flex", gap: 0, marginBottom: 24,
                            background: "rgba(15, 23, 42, 0.5)", borderRadius: 10, padding: 4,
                        }}>
                            <button
                                onClick={() => setIsLogin(true)}
                                style={{
                                    flex: 1, padding: "10px 0", borderRadius: 8, border: "none",
                                    cursor: "pointer", fontWeight: 600, fontSize: 14,
                                    background: isLogin ? "#6366f1" : "transparent",
                                    color: isLogin ? "#fff" : "#64748b",
                                    transition: "all 0.2s",
                                }}
                            >Login</button>
                            <button
                                onClick={() => setIsLogin(false)}
                                style={{
                                    flex: 1, padding: "10px 0", borderRadius: 8, border: "none",
                                    cursor: "pointer", fontWeight: 600, fontSize: 14,
                                    background: !isLogin ? "#6366f1" : "transparent",
                                    color: !isLogin ? "#fff" : "#64748b",
                                    transition: "all 0.2s",
                                }}
                            >Sign Up</button>
                        </div>

                        {error && (
                            <div style={{
                                padding: "10px 14px", borderRadius: 8, marginBottom: 16,
                                background: "rgba(239, 68, 68, 0.15)",
                                color: "#f87171", fontSize: 13, fontWeight: 500,
                                border: "1px solid rgba(239, 68, 68, 0.3)",
                            }}>{error}</div>
                        )}

                        <form onSubmit={handleSubmit} style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                            <input
                                type="text" placeholder="Username" required
                                value={form.username}
                                onChange={e => setForm({ ...form, username: e.target.value })}
                                style={inputStyle}
                            />

                            {!isLogin && (
                                <>
                                    <input
                                        type="text" placeholder="Full Name"
                                        value={form.name}
                                        onChange={e => setForm({ ...form, name: e.target.value })}
                                        style={inputStyle}
                                    />
                                    <input
                                        type="email" placeholder="Gmail Address" required
                                        value={form.email}
                                        onChange={e => setForm({ ...form, email: e.target.value })}
                                        style={inputStyle}
                                    />
                                    <select
                                        value={form.role}
                                        onChange={e => setForm({ ...form, role: e.target.value })}
                                        style={{ ...inputStyle, cursor: "pointer" }}
                                    >
                                        <option value="teacher">Teacher / Invigilator</option>
                                        <option value="admin">Admin</option>
                                    </select>
                                </>
                            )}

                            <input
                                type="password" placeholder="Password" required minLength={6}
                                value={form.password}
                                onChange={e => setForm({ ...form, password: e.target.value })}
                                style={inputStyle}
                            />

                            <button
                                type="submit" disabled={loading}
                                style={{
                                    padding: "12px 0", borderRadius: 10, border: "none",
                                    fontSize: 15, fontWeight: 700, cursor: "pointer",
                                    background: loading ? "#475569" : "linear-gradient(135deg, #6366f1, #8b5cf6)",
                                    color: "#fff", marginTop: 6,
                                    transition: "all 0.2s",
                                }}
                            >{loading ? "Please wait..." : isLogin ? "Sign In" : "Send Verification Code"}</button>
                        </form>
                    </>
                )}
            </div>
        </div>
    );
}

const inputStyle: React.CSSProperties = {
    padding: "12px 16px",
    borderRadius: 10,
    border: "1px solid rgba(148, 163, 184, 0.2)",
    background: "rgba(15, 23, 42, 0.6)",
    color: "#f1f5f9",
    fontSize: 14,
    outline: "none",
    transition: "border-color 0.2s",
};
