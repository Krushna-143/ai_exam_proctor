"use client";

import React from "react";

interface Student {
    id: number;
    risk_score: number;
    severity: string;
    behavior: string;
    center?: [number, number];
    bbox?: [number, number, number, number];
}

interface SeatingMapProps {
    students: Student[];
    frameWidth?: number;
    frameHeight?: number;
}

const SEVERITY_COLORS: Record<string, string> = {
    normal: "#22c55e",
    low: "#eab308",
    medium: "#f97316",
    high: "#ef4444",
};

export default function SeatingMap({ students, frameWidth = 1280, frameHeight = 720 }: SeatingMapProps) {
    const mapWidth = 460;
    const mapHeight = 280;
    const padding = 30;

    // Scale student positions to fit the map
    const scaleX = (x: number) => padding + (x / frameWidth) * (mapWidth - 2 * padding);
    const scaleY = (y: number) => padding + (y / frameHeight) * (mapHeight - 2 * padding);

    return (
        <div style={{ position: "relative" }}>
            <svg width={mapWidth} height={mapHeight} style={{
                borderRadius: 12,
                background: "rgba(15, 23, 42, 0.7)",
                border: "1px solid rgba(99, 102, 241, 0.15)",
            }}>
                {/* Grid lines */}
                {[...Array(6)].map((_, i) => (
                    <line key={`vl${i}`}
                        x1={padding + i * (mapWidth - 2 * padding) / 5} y1={padding}
                        x2={padding + i * (mapWidth - 2 * padding) / 5} y2={mapHeight - padding}
                        stroke="rgba(148, 163, 184, 0.08)" strokeWidth={1}
                    />
                ))}
                {[...Array(4)].map((_, i) => (
                    <line key={`hl${i}`}
                        x1={padding} y1={padding + i * (mapHeight - 2 * padding) / 3}
                        x2={mapWidth - padding} y2={padding + i * (mapHeight - 2 * padding) / 3}
                        stroke="rgba(148, 163, 184, 0.08)" strokeWidth={1}
                    />
                ))}

                {/* Teacher desk at top */}
                <rect x={mapWidth / 2 - 50} y={8} width={100} height={18} rx={4}
                    fill="rgba(99, 102, 241, 0.2)" stroke="rgba(99, 102, 241, 0.4)" strokeWidth={1}
                />
                <text x={mapWidth / 2} y={21} textAnchor="middle" fill="#818cf8" fontSize={10} fontWeight={600}>
                    TEACHER
                </text>

                {/* Student dots */}
                {students.map((s) => {
                    // Use center from live stats or estimate from bbox
                    let cx = mapWidth / 2;
                    let cy = mapHeight / 2;
                    if (s.bbox) {
                        const [x, y, w, h] = s.bbox;
                        cx = scaleX(x + w / 2);
                        cy = scaleY(y + h / 2);
                    }

                    const color = SEVERITY_COLORS[s.severity] || "#22c55e";
                    const radius = s.severity === "high" ? 16 : s.severity === "medium" ? 14 : 12;

                    return (
                        <g key={s.id}>
                            {/* Pulse animation for high risk */}
                            {(s.severity === "high" || s.severity === "medium") && (
                                <circle cx={cx} cy={cy} r={radius + 6}
                                    fill="none" stroke={color} strokeWidth={1.5} opacity={0.3}
                                >
                                    <animate attributeName="r" from={radius + 2} to={radius + 12} dur="1.5s" repeatCount="indefinite" />
                                    <animate attributeName="opacity" from={0.5} to={0} dur="1.5s" repeatCount="indefinite" />
                                </circle>
                            )}

                            {/* Student dot */}
                            <circle cx={cx} cy={cy} r={radius}
                                fill={color} opacity={0.85}
                                stroke="rgba(255,255,255,0.3)" strokeWidth={2}
                                style={{ transition: "all 0.3s ease" }}
                            />
                            {/* Student ID */}
                            <text x={cx} y={cy + 4} textAnchor="middle"
                                fill="#fff" fontSize={10} fontWeight={700}
                            >{s.id}</text>
                            {/* Risk label */}
                            <text x={cx} y={cy + radius + 14} textAnchor="middle"
                                fill={color} fontSize={9} fontWeight={600}
                            >{(s.risk_score * 100).toFixed(0)}%</text>
                        </g>
                    );
                })}

                {/* Empty state */}
                {students.length === 0 && (
                    <text x={mapWidth / 2} y={mapHeight / 2} textAnchor="middle"
                        fill="#64748b" fontSize={13}
                    >No students detected</text>
                )}
            </svg>

            {/* Legend */}
            <div style={{
                display: "flex", gap: 14, justifyContent: "center", marginTop: 10,
                fontSize: 11, color: "#94a3b8",
            }}>
                {Object.entries(SEVERITY_COLORS).map(([level, color]) => (
                    <span key={level} style={{ display: "flex", alignItems: "center", gap: 4 }}>
                        <span style={{
                            width: 8, height: 8, borderRadius: "50%",
                            background: color, display: "inline-block",
                        }} />
                        {level.charAt(0).toUpperCase() + level.slice(1)}
                    </span>
                ))}
            </div>
        </div>
    );
}
