import os
import uuid
import re
from datetime import datetime

# =========================
# OFFLINE MODE
# =========================
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

import cv2
import torch
from PIL import Image

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    session,
    flash,
    url_for
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering
)

from ultralytics import YOLO
from diffusers import StableDiffusionPipeline

from database import init_db, get_connection


# =========================
# FLASK APP
# =========================
app = Flask(__name__)
app.secret_key = "ai_vision_secret_key"


# =========================
# FOLDERS
# =========================
UPLOAD_FOLDER = "static/uploads"
DETECTED_FOLDER = "static/detected"
GENERATED_FOLDER = "static/generated"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DETECTED_FOLDER, exist_ok=True)
os.makedirs(GENERATED_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


# =========================
# DEVICE
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using Device:", device)

init_db()


# =========================
# HELPERS
# =========================
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required():
    return "user_id" in session


def valid_password(password):
    return (
        len(password) >= 6
        and re.search(r"[A-Za-z]", password)
        and re.search(r"[0-9]", password)
    )


def save_history(image_path, result_type, result_text):
    conn = get_connection()

    conn.execute(
        """
        INSERT INTO history(
            user_id,
            image_path,
            result_type,
            result_text,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            session["user_id"],
            image_path,
            result_type,
            result_text,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )

    conn.commit()
    conn.close()


# =========================
# LOAD AI MODELS OFFLINE
# =========================

print("Loading BLIP Caption Model...")

caption_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    local_files_only=True
)

caption_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    local_files_only=True
).to(device)

caption_model.eval()

print("BLIP Caption Loaded")


print("Loading BLIP VQA Model...")

vqa_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base",
    local_files_only=True
)

vqa_model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base",
    local_files_only=True
).to(device)

vqa_model.eval()

print("BLIP VQA Loaded")


print("Loading YOLOv8...")

yolo_model = YOLO("yolov8n.pt")

print("YOLOv8 Loaded")


print("Loading Stable Diffusion...")

image_pipe = StableDiffusionPipeline.from_pretrained(
    "segmind/tiny-sd",
    torch_dtype=torch.float32,
    use_safetensors=False,
    local_files_only=True,
    safety_checker=None,
    requires_safety_checker=False
)

image_pipe = image_pipe.to(device)

print("Stable Diffusion Loaded")


# =========================
# ROUTES
# =========================
@app.route("/")
def index():

    if login_required():
        return redirect(url_for("dashboard"))

    return redirect(url_for("login"))


# =========================
# SIGNUP
# =========================
@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not email or not password:
            flash("All fields are required.")
            return redirect(url_for("signup"))

        if not valid_password(password):
            flash("Password must contain letters and numbers.")
            return redirect(url_for("signup"))

        conn = get_connection()

        existing = conn.execute(
            "SELECT * FROM users WHERE username=? OR email=?",
            (username, email)
        ).fetchone()

        if existing:
            conn.close()
            flash("Username or email already exists.")
            return redirect(url_for("signup"))

        conn.execute(
            """
            INSERT INTO users(username, email, password)
            VALUES (?, ?, ?)
            """,
            (
                username,
                email,
                generate_password_hash(password)
            )
        )

        conn.commit()
        conn.close()

        flash("Signup successful. Please login.")

        return redirect(url_for("login"))

    return render_template("signup.html")


# =========================
# LOGIN
# =========================
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        conn = get_connection()

        user = conn.execute(
            """
            SELECT * FROM users
            WHERE username=? OR email=?
            """,
            (username, username)
        ).fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):

            session["user_id"] = user["id"]
            session["username"] = user["username"]

            return redirect(url_for("dashboard"))

        flash("Invalid username/email or password.")

        return redirect(url_for("login"))

    return render_template("login.html")


# =========================
# LOGOUT
# =========================
@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# =========================
# DASHBOARD
# =========================
@app.route("/dashboard")
def dashboard():

    if not login_required():
        return redirect(url_for("login"))

    return render_template("dashboard.html")


# =========================
# IMAGE ANALYSIS
# =========================
@app.route("/upload", methods=["GET", "POST"])
def upload():

    if not login_required():
        return redirect(url_for("login"))

    if request.method == "POST":

        file = request.files.get("image")

        if not file or file.filename == "":
            flash("Please upload an image.")
            return redirect(url_for("upload"))

        if not allowed_file(file.filename):
            flash("Invalid image format.")
            return redirect(url_for("upload"))

        filename = secure_filename(file.filename)

        unique_name = f"{uuid.uuid4()}_{filename}"

        image_path = os.path.join(
            UPLOAD_FOLDER,
            unique_name
        )

        file.save(image_path)

        image = Image.open(image_path).convert("RGB")

        inputs = caption_processor(
            image,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():

            output = caption_model.generate(
                **inputs,
                max_new_tokens=60,
                num_beams=5
            )

        caption = caption_processor.decode(
            output[0],
            skip_special_tokens=True
        )

        save_history(
            image_path,
            "Image Analysis",
            caption
        )

        return render_template(
            "analysis_result.html",
            image_path=image_path,
            caption=caption
        )

    return render_template("upload.html")


# =========================
# OBJECT DETECTION + VQA
# =========================
@app.route("/detect_vqa", methods=["GET", "POST"])
def detect_vqa():

    if not login_required():
        return redirect(url_for("login"))

    if request.method == "POST":

        file = request.files.get("image")
        question = request.form.get("question", "").strip()

        if not file:
            flash("Upload image.")
            return redirect(url_for("detect_vqa"))

        filename = secure_filename(file.filename)

        unique_name = f"{uuid.uuid4()}_{filename}"

        image_path = os.path.join(
            UPLOAD_FOLDER,
            unique_name
        )

        file.save(image_path)

        results = yolo_model.predict(
            source=image_path,
            conf=0.25,
            imgsz=640,
            save=False
        )

        result = results[0]

        detected_objects = []

        for box in result.boxes:

            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            obj_name = yolo_model.names[cls_id]

            detected_objects.append(
                f"{obj_name} ({conf:.2f})"
            )

        objects_text = (
            ", ".join(sorted(set(detected_objects)))
            if detected_objects else
            "No objects detected."
        )

        detected_img = result.plot()

        detected_name = f"detected_{unique_name}"

        detected_path = os.path.join(
            DETECTED_FOLDER,
            detected_name
        )

        cv2.imwrite(
            detected_path,
            detected_img
        )

        if question:

            image = Image.open(image_path).convert("RGB")

            inputs = vqa_processor(
                image,
                question,
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():

                output = vqa_model.generate(
                    **inputs,
                    max_new_tokens=40,
                    num_beams=5
                )

            answer = vqa_processor.decode(
                output[0],
                skip_special_tokens=True
            )

        else:

            answer = "No question asked."

        final_text = f"""
Detected Objects:
{objects_text}

Question:
{question}

Answer:
{answer}
"""

        save_history(
            detected_path,
            "Object Detection & VQA",
            final_text
        )

        return render_template(
            "detect_vqa_result.html",
            original_image=image_path,
            detected_image=detected_path,
            objects=objects_text,
            question=question,
            answer=answer
        )

    return render_template("detect_vqa.html")


# =========================
# AI IMAGE GENERATION
# =========================
@app.route("/generate", methods=["GET", "POST"])
def generate():

    if not login_required():
        return redirect(url_for("login"))

    generated_image = None
    prompt = ""

    if request.method == "POST":

        prompt = request.form.get("prompt", "").strip()

        if not prompt:
            flash("Please enter prompt.")
            return redirect(url_for("generate"))

        try:

            image = image_pipe(
                prompt,
                num_inference_steps=30,
                guidance_scale=7.5,
                height=512,
                width=512
            ).images[0]

            filename = f"{uuid.uuid4()}.png"

            generated_image = os.path.join(
                GENERATED_FOLDER,
                filename
            )

            image.save(generated_image)

            save_history(
                generated_image,
                "AI Image Generation",
                prompt
            )

        except Exception as e:

            flash(f"Generation failed: {str(e)}")

            return redirect(url_for("generate"))

    return render_template(
        "generate.html",
        generated_image=generated_image,
        prompt=prompt
    )


# =========================
# HISTORY
# =========================
@app.route("/history")
def history():

    if not login_required():
        return redirect(url_for("login"))

    conn = get_connection()

    records = conn.execute(
        """
        SELECT * FROM history
        WHERE user_id=?
        ORDER BY id DESC
        """,
        (session["user_id"],)
    ).fetchall()

    conn.close()

    return render_template(
        "history.html",
        records=records
    )


# =========================
# DELETE HISTORY
# =========================
@app.route("/delete_history/<int:history_id>")
def delete_history(history_id):

    if not login_required():
        return redirect(url_for("login"))

    conn = get_connection()

    conn.execute(
        """
        DELETE FROM history
        WHERE id=? AND user_id=?
        """,
        (
            history_id,
            session["user_id"]
        )
    )

    conn.commit()
    conn.close()

    flash("History deleted.")

    return redirect(url_for("history"))


# =========================
# CLEAR HISTORY
# =========================
@app.route("/clear_history")
def clear_history():

    if not login_required():
        return redirect(url_for("login"))

    conn = get_connection()

    conn.execute(
        """
        DELETE FROM history
        WHERE user_id=?
        """,
        (session["user_id"],)
    )

    conn.commit()
    conn.close()

    flash("All history cleared.")

    return redirect(url_for("history"))


# =========================
# RUN
# =========================
if __name__ == "__main__":

    print("\nProject Running Offline Successfully")
    print("Open: http://127.0.0.1:5000\n")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000,
        use_reloader=False
    )