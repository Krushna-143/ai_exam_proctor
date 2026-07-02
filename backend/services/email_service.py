"""
Email Service for AI Exam Proctor
=================================
Handles:
  1. OTP generation & sending for signup verification
  2. Cheating alert emails with evidence screenshots
"""

import os
import random
import smtplib
import threading
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from datetime import datetime

from backend.config import EMAIL

# In-memory OTP store: {email: {"otp": str, "expires": float, "data": dict}}
_otp_store: dict[str, dict] = {}
OTP_EXPIRY_SECONDS = 300  # 5 minutes

# Email cooldown for cheating alerts per student
_email_cooldown: dict[int, float] = {}
_EMAIL_COOLDOWN_SECS = 30.0  # don't spam same student


def _get_smtp():
    """Create SMTP connection (Gmail)."""
    server = smtplib.SMTP(EMAIL["smtp_server"], EMAIL["smtp_port"])
    server.starttls()
    server.login(EMAIL["sender_email"], EMAIL["sender_password"])
    return server


def _send_email_async(to_email: str, subject: str, html_body: str, attachments: list[str] = None):
    """Send email in a background thread so it doesn't block processing."""
    def _send():
        try:
            if not EMAIL.get("sender_email") or not EMAIL.get("sender_password"):
                print("  ⚠️  Email not configured (set sender_email and sender_password in config.py)")
                return

            msg = MIMEMultipart()
            msg["From"] = f"AI Exam Proctor <{EMAIL['sender_email']}>"
            msg["To"] = to_email
            msg["Subject"] = subject
            msg.attach(MIMEText(html_body, "html"))

            # Attach images
            if attachments:
                for filepath in attachments:
                    if os.path.exists(filepath):
                        with open(filepath, "rb") as f:
                            img = MIMEImage(f.read())
                            img.add_header(
                                "Content-Disposition", "attachment",
                                filename=os.path.basename(filepath),
                            )
                            msg.attach(img)

            server = _get_smtp()
            server.sendmail(EMAIL["sender_email"], to_email, msg.as_string())
            server.quit()
            print(f"  📧 Email sent to {to_email}: {subject}")
        except Exception as e:
            print(f"  ⚠️  Email send failed to {to_email}: {e}")

    thread = threading.Thread(target=_send, daemon=True)
    thread.start()


# ═══════════════════════════════════════════════════════════════
# OTP VERIFICATION
# ═══════════════════════════════════════════════════════════════

def generate_otp(email: str, signup_data: dict) -> str:
    """Generate a 6-digit OTP for email verification and store signup data."""
    otp = str(random.randint(100000, 999999))
    _otp_store[email] = {
        "otp": otp,
        "expires": time.time() + OTP_EXPIRY_SECONDS,
        "data": signup_data,
    }
    # Always print to console as fallback
    print(f"\n{'='*50}")
    print(f"  📧 OTP for {email}: {otp}")
    print(f"  (expires in {OTP_EXPIRY_SECONDS // 60} minutes)")
    print(f"{'='*50}\n")
    return otp


def verify_otp(email: str, otp: str) -> dict | None:
    """Verify OTP and return signup data if valid. Returns None if invalid."""
    entry = _otp_store.get(email)
    if not entry:
        return None
    if time.time() > entry["expires"]:
        del _otp_store[email]
        return None
    if entry["otp"] != otp:
        return None

    # OTP matches — consume it
    data = entry["data"]
    del _otp_store[email]
    return data


def send_otp_email(email: str, otp: str) -> bool:
    """Send OTP verification email. Returns True if sent, False if failed."""
    html = f"""
    <div style="font-family: 'Segoe UI', Arial, sans-serif; max-width: 480px; margin: auto;
                padding: 32px; background: #f8fafc; border-radius: 16px;">
        <div style="text-align: center; margin-bottom: 24px;">
            <div style="width: 56px; height: 56px; border-radius: 50%;
                        background: linear-gradient(135deg, #6366f1, #8b5cf6);
                        display: inline-flex; align-items: center; justify-content: center;
                        font-size: 24px;">🛡️</div>
            <h2 style="color: #1e293b; margin: 12px 0 4px;">AI Exam Proctor</h2>
            <p style="color: #64748b; font-size: 13px;">Email Verification</p>
        </div>
        <div style="background: white; border-radius: 12px; padding: 24px; text-align: center;
                    border: 1px solid #e2e8f0;">
            <p style="color: #334155; font-size: 14px; margin-bottom: 16px;">
                Your verification code is:
            </p>
            <div style="font-size: 36px; font-weight: 800; letter-spacing: 8px;
                        color: #6366f1; padding: 12px; background: #f1f5f9; border-radius: 8px;
                        display: inline-block;">
                {otp}
            </div>
            <p style="color: #94a3b8; font-size: 12px; margin-top: 16px;">
                This code expires in 5 minutes. Do not share it with anyone.
            </p>
        </div>
    </div>
    """
    # Try synchronous send (with timeout) so we know if it actually worked
    try:
        if not EMAIL.get("sender_email") or not EMAIL.get("sender_password"):
            print("  ⚠️  Email not configured")
            return False

        msg = MIMEMultipart()
        msg["From"] = f"AI Exam Proctor <{EMAIL['sender_email']}>"
        msg["To"] = email
        msg["Subject"] = f"AI Exam Proctor — Verification Code: {otp}"
        msg.attach(MIMEText(html, "html"))

        server = smtplib.SMTP(EMAIL["smtp_server"], EMAIL["smtp_port"], timeout=10)
        server.starttls()
        server.login(EMAIL["sender_email"], EMAIL["sender_password"])
        server.sendmail(EMAIL["sender_email"], email, msg.as_string())
        server.quit()
        print(f"  📧 OTP email sent to {email}")
        return True
    except Exception as e:
        print(f"  ⚠️  OTP email failed to {email}: {e}")
        return False


# ═══════════════════════════════════════════════════════════════
# CHEATING ALERT EMAIL
# ═══════════════════════════════════════════════════════════════

def send_cheating_alert(
    student_id: int,
    risk_score: float,
    behavior: str,
    screenshot_path: str,
    session_id: str,
    recipient_emails: list[str],
):
    """
    Send cheating alert email with evidence screenshot to admins and session teacher.
    Uses a dedicated thread with its own SMTP connection.
    """
    now = time.time()
    last_sent = _email_cooldown.get(student_id, 0)
    if now - last_sent < _EMAIL_COOLDOWN_SECS:
        print(f"  ⏳ Email cooldown active for student {student_id} ({_EMAIL_COOLDOWN_SECS - (now - last_sent):.0f}s remaining)")
        return
    _email_cooldown[student_id] = now

    timestamp = datetime.now().strftime("%I:%M:%S %p, %d %B %Y")
    severity = "🔴 HIGH" if risk_score >= 0.8 else "🟠 MEDIUM"

    html = f"""
    <div style="font-family: 'Segoe UI', Arial, sans-serif; max-width: 560px; margin: auto;
                padding: 32px; background: #fef2f2; border-radius: 16px;
                border: 2px solid #fecaca;">
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="color: #dc2626; margin: 0;">⚠️ CHEATING ALERT</h2>
            <p style="color: #64748b; font-size: 13px; margin: 4px 0;">
                AI Exam Proctoring System — Session: {session_id}
            </p>
        </div>

        <div style="background: white; border-radius: 12px; padding: 20px;
                    border: 1px solid #fecaca;">
            <table style="width: 100%; font-size: 14px; color: #334155;">
                <tr><td style="padding: 6px 0; font-weight: 600;">Student</td>
                    <td>Student {student_id}</td></tr>
                <tr><td style="padding: 6px 0; font-weight: 600;">Risk Score</td>
                    <td style="color: #dc2626; font-weight: 700;">{risk_score:.0%} {severity}</td></tr>
                <tr><td style="padding: 6px 0; font-weight: 600;">Behavior</td>
                    <td>{behavior}</td></tr>
                <tr><td style="padding: 6px 0; font-weight: 600;">Time</td>
                    <td>{timestamp}</td></tr>
            </table>
        </div>

        <p style="color: #64748b; font-size: 12px; text-align: center; margin-top: 16px;">
            Evidence screenshot is attached. A full PDF report will be available after the exam ends.
        </p>
    </div>
    """

    subject = f"⚠️ Cheating Alert — Student {student_id} ({risk_score:.0%} risk)"

    def _do_send():
        sender = EMAIL.get("sender_email", "")
        password = EMAIL.get("sender_password", "")
        if not sender or not password:
            print("  ⚠️ EMAIL NOT CONFIGURED — cannot send cheating alert")
            return

        for to_email in recipient_emails:
            if not to_email:
                continue
            try:
                print(f"  📧 Connecting to SMTP for {to_email}...")
                msg = MIMEMultipart()
                msg["From"] = f"AI Exam Proctor <{sender}>"
                msg["To"] = to_email
                msg["Subject"] = subject
                msg.attach(MIMEText(html, "html"))

                # Attach screenshot
                if screenshot_path and os.path.exists(screenshot_path):
                    with open(screenshot_path, "rb") as f:
                        img = MIMEImage(f.read())
                        img.add_header(
                            "Content-Disposition", "attachment",
                            filename=os.path.basename(screenshot_path),
                        )
                        msg.attach(img)
                    print(f"  📎 Screenshot attached: {os.path.basename(screenshot_path)}")
                else:
                    print(f"  ⚠️ Screenshot not found: {screenshot_path}")

                server = smtplib.SMTP(EMAIL["smtp_server"], EMAIL["smtp_port"])
                server.starttls()
                server.login(sender, password)
                server.sendmail(sender, to_email, msg.as_string())
                server.quit()
                print(f"  ✅ CHEATING ALERT EMAIL SENT to {to_email}")
            except Exception as e:
                print(f"  ❌ FAILED to send alert to {to_email}: {e}")
                import traceback; traceback.print_exc()

    print(f"  📧 Starting email send for student {student_id} to {recipient_emails}")
    thread = threading.Thread(target=_do_send, daemon=True)
    thread.start()
