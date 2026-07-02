"use client";

import { useState, useEffect, useRef } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { isAuthenticated, getMe, logout } from "@/lib/api";
import styles from "./Navbar.module.css";

interface UserInfo {
    username: string;
    email: string;
    role: string;
    name: string;
}

export default function Navbar() {
    const pathname = usePathname();
    const router = useRouter();
    const [user, setUser] = useState<UserInfo | null>(null);
    const [showDropdown, setShowDropdown] = useState(false);
    const dropdownRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (isAuthenticated()) {
            getMe().then(data => {
                if (data.user) setUser(data.user);
            }).catch(() => { });
        }
    }, [pathname]);

    // Close dropdown on outside click
    useEffect(() => {
        const handler = (e: MouseEvent) => {
            if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
                setShowDropdown(false);
            }
        };
        document.addEventListener("mousedown", handler);
        return () => document.removeEventListener("mousedown", handler);
    }, []);

    const handleLogout = () => {
        logout();
        setUser(null);
        setShowDropdown(false);
        router.push("/login");
    };

    const initials = user?.name
        ? user.name.split(" ").map(w => w[0]).join("").toUpperCase().slice(0, 2)
        : "??";

    const roleLabel = user?.role === "admin" ? "Admin" : "Teacher";
    const roleColor = user?.role === "admin" ? "#f59e0b" : "#6366f1";

    return (
        <nav className={styles.navbar}>
            <Link href="/" className={styles.brand}>
                <div className={styles.brandIcon}>
                    <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
                        <circle cx="12" cy="12" r="3" />
                    </svg>
                </div>
                <span className={styles.brandText}>
                    AI Exam<span className={styles.brandAccent}>Proctor</span>
                </span>
            </Link>
            <div className={styles.links}>
                <Link
                    href="/"
                    className={`${styles.link} ${pathname === "/" ? styles.active : ""}`}
                >
                    Home
                </Link>
                <Link
                    href="/dashboard"
                    className={`${styles.link} ${pathname === "/dashboard" ? styles.active : ""}`}
                >
                    Dashboard
                </Link>
                <Link
                    href="/history"
                    className={`${styles.link} ${pathname === "/history" ? styles.active : ""}`}
                >
                    History
                </Link>
                {user?.role === "admin" && (
                    <Link
                        href="/settings"
                        className={`${styles.link} ${pathname === "/settings" ? styles.active : ""}`}
                    >
                        ⚙️ Settings
                    </Link>
                )}

                {/* Profile / Auth */}
                {user ? (
                    <div ref={dropdownRef} style={{ position: "relative" }}>
                        <button
                            onClick={() => setShowDropdown(!showDropdown)}
                            style={{
                                display: "flex", alignItems: "center", gap: 8,
                                background: "rgba(99, 102, 241, 0.1)",
                                border: "1px solid rgba(99, 102, 241, 0.3)",
                                borderRadius: 12, padding: "6px 14px 6px 6px",
                                cursor: "pointer", transition: "all 0.2s",
                            }}
                        >
                            <div style={{
                                width: 32, height: 32, borderRadius: "50%",
                                background: `linear-gradient(135deg, ${roleColor}, ${roleColor}cc)`,
                                display: "flex", alignItems: "center", justifyContent: "center",
                                color: "#fff", fontWeight: 700, fontSize: 12,
                            }}>{initials}</div>
                            <span style={{ color: "#f1f5f9", fontSize: 13, fontWeight: 600 }}>
                                {user.name || user.username}
                            </span>
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#94a3b8" strokeWidth="2">
                                <polyline points="6 9 12 15 18 9" />
                            </svg>
                        </button>

                        {showDropdown && (
                            <div style={{
                                position: "absolute", top: "calc(100% + 8px)", right: 0,
                                width: 260, borderRadius: 14,
                                background: "rgba(30, 41, 59, 0.98)",
                                backdropFilter: "blur(20px)",
                                border: "1px solid rgba(99, 102, 241, 0.2)",
                                boxShadow: "0 20px 40px rgba(0, 0, 0, 0.5)",
                                padding: 0, overflow: "hidden",
                                zIndex: 1000,
                                animation: "fadeIn 0.15s ease-out",
                            }}>
                                {/* Profile Header */}
                                <div style={{
                                    padding: "18px 16px",
                                    borderBottom: "1px solid rgba(148, 163, 184, 0.1)",
                                    background: "rgba(99, 102, 241, 0.05)",
                                }}>
                                    <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                                        <div style={{
                                            width: 44, height: 44, borderRadius: "50%",
                                            background: `linear-gradient(135deg, ${roleColor}, ${roleColor}cc)`,
                                            display: "flex", alignItems: "center", justifyContent: "center",
                                            color: "#fff", fontWeight: 700, fontSize: 16,
                                        }}>{initials}</div>
                                        <div>
                                            <div style={{ color: "#f1f5f9", fontWeight: 600, fontSize: 14 }}>
                                                {user.name || user.username}
                                            </div>
                                            <div style={{ color: "#94a3b8", fontSize: 12, marginTop: 2 }}>
                                                {user.email}
                                            </div>
                                        </div>
                                    </div>
                                    <div style={{
                                        marginTop: 10,
                                        display: "inline-block",
                                        padding: "3px 10px",
                                        borderRadius: 6,
                                        fontSize: 11,
                                        fontWeight: 700,
                                        background: `${roleColor}20`,
                                        color: roleColor,
                                        border: `1px solid ${roleColor}40`,
                                    }}>{roleLabel}</div>
                                </div>

                                {/* Menu Items */}
                                <div style={{ padding: "6px 0" }}>
                                    <div
                                        style={{
                                            padding: "10px 16px", display: "flex", alignItems: "center", gap: 10,
                                            color: "#e2e8f0", fontSize: 13, cursor: "default",
                                        }}
                                    >
                                        <span style={{ fontSize: 15 }}>👤</span>
                                        <div>
                                            <div style={{ fontWeight: 500 }}>Username</div>
                                            <div style={{ color: "#94a3b8", fontSize: 12 }}>{user.username}</div>
                                        </div>
                                    </div>
                                    <div
                                        style={{
                                            padding: "10px 16px", display: "flex", alignItems: "center", gap: 10,
                                            color: "#e2e8f0", fontSize: 13, cursor: "default",
                                        }}
                                    >
                                        <span style={{ fontSize: 15 }}>📧</span>
                                        <div>
                                            <div style={{ fontWeight: 500 }}>Email</div>
                                            <div style={{ color: "#94a3b8", fontSize: 12 }}>{user.email}</div>
                                        </div>
                                    </div>
                                </div>

                                {/* Logout */}
                                <div style={{
                                    borderTop: "1px solid rgba(148, 163, 184, 0.1)",
                                    padding: 6,
                                }}>
                                    <button
                                        onClick={handleLogout}
                                        style={{
                                            width: "100%", padding: "10px 16px",
                                            display: "flex", alignItems: "center", gap: 10,
                                            background: "transparent", border: "none",
                                            borderRadius: 8,
                                            color: "#ef4444", fontSize: 13, fontWeight: 600,
                                            cursor: "pointer",
                                            transition: "background 0.15s",
                                        }}
                                        onMouseEnter={e => (e.currentTarget.style.background = "rgba(239, 68, 68, 0.1)")}
                                        onMouseLeave={e => (e.currentTarget.style.background = "transparent")}
                                    >
                                        <span style={{ fontSize: 15 }}>🚪</span>
                                        Logout
                                    </button>
                                </div>
                            </div>
                        )}

                        <style>{`
                            @keyframes fadeIn {
                                from { opacity: 0; transform: translateY(-4px); }
                                to { opacity: 1; transform: translateY(0); }
                            }
                        `}</style>
                    </div>
                ) : (
                    <Link
                        href="/login"
                        style={{
                            padding: "8px 18px", borderRadius: 10, fontSize: 13, fontWeight: 600,
                            background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
                            color: "#fff", textDecoration: "none",
                            transition: "all 0.2s",
                        }}
                    >
                        Login
                    </Link>
                )}
            </div>
        </nav>
    );
}
