"""
sign_in.py — Secure authentication module for the Small Business Dashboard.

Integrates with the existing app.py. Provides:
  • Sign-up with server-side validation and password hashing (scrypt via Werkzeug)
  • Sign-in with session-based authentication
  • CSRF token protection on all forms
  • Basic brute-force rate limiting (per-IP, in-memory)
  • Logout and route protection via a login_required decorator

Usage:
  Run this file directly (python sign_in.py) for a standalone demo,
  or import and register the auth_bp blueprint in your main app.py.
"""

import os
import re
import time
import secrets
import functools
from collections import defaultdict

from flask import (
    Flask, Blueprint, render_template, request,
    redirect, url_for, session, flash, g
)
from werkzeug.security import generate_password_hash, check_password_hash


# ---------------------------------------------------------------------------
# Blueprint setup
# ---------------------------------------------------------------------------
auth_bp = Blueprint("auth", __name__, template_folder="templates",
                    static_folder="static")

# ---------------------------------------------------------------------------
# In-memory user store  (swap for a real DB in production)
# ---------------------------------------------------------------------------
USERS: dict[str, dict] = {}
# Structure: { email: { "name": ..., "password_hash": ... } }

# ---------------------------------------------------------------------------
# Simple rate limiter — blocks an IP after too many failed logins
# ---------------------------------------------------------------------------
_login_attempts: dict[str, list[float]] = defaultdict(list)
MAX_ATTEMPTS = 5          # per window
WINDOW_SECONDS = 300      # 5-minute window


def _is_rate_limited(ip: str) -> bool:
    now = time.time()
    attempts = _login_attempts[ip]
    # prune old entries
    _login_attempts[ip] = [t for t in attempts if now - t < WINDOW_SECONDS]
    return len(_login_attempts[ip]) >= MAX_ATTEMPTS


def _record_failed_attempt(ip: str) -> None:
    _login_attempts[ip].append(time.time())


# ---------------------------------------------------------------------------
# CSRF helpers
# ---------------------------------------------------------------------------
def _generate_csrf_token() -> str:
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(32)
    return session["_csrf_token"]


def _validate_csrf(form_token: str | None) -> bool:
    return form_token is not None and form_token == session.get("_csrf_token")


# Make token available in all templates rendered by this blueprint
@auth_bp.app_context_processor
def inject_csrf():
    return {"csrf_token": _generate_csrf_token}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


def _validate_signup(name: str, email: str, password: str, confirm: str) -> list[str]:
    errors: list[str] = []
    if not name or len(name.strip()) < 2:
        errors.append("Please enter your full name (at least 2 characters).")
    if not _EMAIL_RE.match(email):
        errors.append("Please enter a valid email address.")
    if email.lower() in USERS:
        errors.append("An account with this email already exists.")
    if len(password) < 8:
        errors.append("Password must be at least 8 characters.")
    if not re.search(r"[A-Z]", password):
        errors.append("Password must contain at least one uppercase letter.")
    if not re.search(r"[0-9]", password):
        errors.append("Password must contain at least one number.")
    if password != confirm:
        errors.append("Passwords do not match.")
    return errors


def _validate_signin(email: str, password: str) -> list[str]:
    errors: list[str] = []
    if not email:
        errors.append("Please enter your email address.")
    if not password:
        errors.append("Please enter your password.")
    return errors


# ---------------------------------------------------------------------------
# login_required decorator — protects routes
# ---------------------------------------------------------------------------
def login_required(view):
    @functools.wraps(view)
    def wrapped(**kwargs):
        if "user_email" not in session:
            flash("Please sign in to access that page.", "info")
            return redirect(url_for("auth.signin"))
        return view(**kwargs)
    return wrapped


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        # CSRF check
        if not _validate_csrf(request.form.get("csrf_token")):
            flash("Session expired. Please try again.", "error")
            return redirect(url_for("auth.signup"))

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        errors = _validate_signup(name, email, password, confirm)
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("signup.html", name=name, email=email)

        # Store user with hashed password
        USERS[email] = {
            "name": name,
            "password_hash": generate_password_hash(password),
        }

        flash("Account created successfully! Please sign in.", "success")
        return redirect(url_for("auth.signin"))

    return render_template("signup.html", name="", email="")


@auth_bp.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "POST":
        if not _validate_csrf(request.form.get("csrf_token")):
            flash("Session expired. Please try again.", "error")
            return redirect(url_for("auth.signin"))

        ip = request.remote_addr or "unknown"
        if _is_rate_limited(ip):
            flash("Too many failed attempts. Please wait a few minutes.", "error")
            return render_template("signin.html", email="")

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        errors = _validate_signin(email, password)
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("signin.html", email=email)

        user = USERS.get(email)
        if user is None or not check_password_hash(user["password_hash"], password):
            _record_failed_attempt(ip)
            flash("Invalid email or password.", "error")
            return render_template("signin.html", email=email)

        # Success — set session
        session.permanent = True
        session["user_email"] = email
        session["user_name"] = user["name"]
        flash(f"Welcome back, {user['name']}!", "success")
        return redirect(url_for("auth.dashboard"))

    return render_template("signin.html", email="")


@auth_bp.route("/logout")
def logout():
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.signin"))


@auth_bp.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html",
                           user_name=session.get("user_name", "User"))


# ---------------------------------------------------------------------------
# Standalone runner (for demo / development)
# ---------------------------------------------------------------------------
def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get(
        "SECRET_KEY", secrets.token_hex(32)
    )
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    # In production, also set SESSION_COOKIE_SECURE = True behind HTTPS

    app.register_blueprint(auth_bp)

    # Redirect root to sign-in
    @app.route("/")
    def root():
        return redirect(url_for("auth.signin"))

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(debug=True, port=4001)