"""Local research interface. The demo never stores submitted news."""
import os
import re
import secrets
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "Backend"))
app = Flask(__name__)
app.config.update(SECRET_KEY=secrets.token_hex(32), SESSION_COOKIE_SAMESITE="Lax",
                  MAX_CONTENT_LENGTH=65536, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
predict = None
if os.getenv("NEWS_MODELS"):
    from hybrid import Pipeline
    predict = Pipeline().load(os.environ["NEWS_MODELS"]).predict
elif os.getenv("NEWS_LEGACY") == "1":
    from legacy_model import predict


def connect():
    folder = Path(app.instance_path)
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "accounts.sqlite3")
    db.executescript((ROOT / "db.sql").read_text(encoding="utf8"))
    return db


@app.before_request
def protect_forms():
    session.setdefault("csrf", secrets.token_hex(24))
    if request.method == "POST" and request.form.get("csrf") != session["csrf"]:
        abort(400)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/home")
def home():
    return render_template("home.html", ready=predict is not None)


@app.get("/about")
def about():
    return render_template("about.html")


@app.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.post("/register")
def register():
    name = request.form["name"].strip()
    email = request.form["email"].strip()
    password = request.form["password"]
    if not name or "@" not in email or len(password) < 8 or password != request.form["c_password"]:
        return render_template("index.html", message="Enter a name, email and matching passwords of at least 8 characters.")
    with closing(connect()) as db:
        try:
            with db:
                db.execute("INSERT INTO users VALUES (?, ?, ?)", (email, name, generate_password_hash(password)))
        except sqlite3.IntegrityError:
            return render_template("index.html", message="Account already exists.")
    return redirect(url_for("index", _anchor="login"))


@app.post("/login")
def login():
    with closing(connect()) as db:
        row = db.execute("SELECT password_hash FROM users WHERE email=?",
                         (request.form["email"].strip(),)).fetchone()
    if not row or not check_password_hash(row[0], request.form["password"]):
        return render_template("index.html", message="Invalid email or password.")
    session.clear()
    session["signed_in"] = True
    return redirect(url_for("home"))


@app.post("/prediction")
def prediction():
    if predict is None:
        abort(503, "Model unavailable. See README for setup.")
    words = re.findall(r"\w+", request.form["text"].lower())[:100]
    if len(words) < 2:
        return render_template("home.html", ready=True, error="Enter at least two words."), 422
    # Remove all instances of one distinct word per pass.
    targets = list(dict.fromkeys(words))[:35]
    variants = [" ".join(w for w in words if w != target) for target in targets]
    score, *masked = predict([" ".join(words)] + variants)
    impacts = [(word, round((score - other) * 100, 2)) for word, other in zip(targets, masked)]
    impacts.sort(key=lambda pair: abs(pair[1]), reverse=True)
    peak = max(abs(v) for _, v in impacts) or 1
    bars = [dict(token=w, score=v, rel_bar=100*abs(v)/peak) for w, v in impacts[:8] if v]
    return render_template("home.html", ready=True, prediction="Real" if score >= .5 else "Fake",
                           actual_value=round(100 * score, 2), bars=bars,
                           text=request.form["text"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)

