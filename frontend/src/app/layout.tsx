import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Exam Proctor — Cheating Detection System",
  description:
    "AI-Powered Classroom Cheating Detection System — Real-time exam proctoring with computer vision",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        <div className="bg-grid" />
        <div className="bg-glow glow-1" />
        <div className="bg-glow glow-2" />
        <div className="bg-glow glow-3" />
        {children}
      </body>
    </html>
  );
}
