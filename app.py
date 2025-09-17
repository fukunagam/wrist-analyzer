import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, request, url_for, send_from_directory
import mediapipe as mp
from werkzeug.utils import secure_filename
import pandas as pd
import imageio
import time

app = Flask(__name__)

# ベースディレクトリを絶対パスで指定
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
RESULT_FOLDER = os.path.join(BASE_DIR, 'results')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return '''
    <!doctype html>
    <html>
    <head>
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>動画アップロード</title>
      <style>
        body { font-family: sans-serif; padding: 20px; }
        label, input[type="radio"] { font-size: 1.2em; }
        input[type="file"] { font-size: 1.2em; margin-top: 10px; }
        input[type="submit"] { font-size: 1.4em; padding: 10px 20px; margin-top: 15px; }
        .radio-group { margin-bottom: 15px; }
      </style>
    </head>
    <body>
      <h1>手首の軌跡とグラフを表示します</h1>
      <form method="post" enctype="multipart/form-data" action="/upload">
        <div class="radio-group">
          <label><input type="radio" name="hand" value="right" checked> 右手</label><br>
          <label><input type="radio" name="hand" value="left"> 左手(鏡像の右手)</label>
        </div>
        <input type="file" name="video" accept="video/*" required><br>
        <input type="submit" value="アップロード">
      </form>
    </body>
    </html>
    '''

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return '動画ファイルがありません', 400
    file = request.files['video']
    if file.filename == '':
        return 'ファイルが選択されていません', 400
    if not allowed_file(file.filename):
        return '対応していないファイル形式です', 400

    hand = request.form.get('hand', 'right')
    
    # タイムスタンプ付きで安全なファイル名
    timestamp = int(time.time())
    filename = f"{timestamp}_{secure_filename(file.filename)}"
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(video_path)  # 永続保存

    scatter_img, gif_img, csv_file, time_y_img, time_dy_img = process_video(video_path, filename, hand)

    # ダウンロードリンク付きで結果表示
    return f'''
    <h2>処理完了しました！</h2>
    <h3>選択された手: {'右手' if hand == 'right' else '左手'}</h3>
    <h3>アップロード動画</h3>
    <a href="{url_for('serve_upload_file', filename=filename)}" download>{filename}</a><br><br>
    
    <h3>手首軌跡（散布図）</h3>
    <img src="{url_for('serve_result_file', filename=os.path.basename(scatter_img))}" style="max-width:100%;"><br>
    <a href="{url_for('serve_result_file', filename=os.path.basename(scatter_img))}" download>画像をダウンロード</a><br><br>

    <h3>手首軌跡（GIFアニメ）</h3>
    <img src="{url_for('serve_result_file', filename=os.path.basename(gif_img))}" style="max-width:100%;"><br>
    <a href="{url_for('serve_result_file', filename=os.path.basename(gif_img))}" download>GIFをダウンロード</a><br><br>

    <h3>Y vs 時間</h3>
    <img src="{url_for('serve_result_file', filename=os.path.basename(time_y_img))}" style="max-width:100%;"><br>
    <a href="{url_for('serve_result_file', filename=os.path.basename(time_y_img))}" download>画像をダウンロード</a><br><br>

    <h3>dY/dt vs 時間</h3>
    <img src="{url_for('serve_result_file', filename=os.path.basename(time_dy_img))}" style="max-width:100%;"><br>
    <a href="{url_for('serve_result_file', filename=os.path.basename(time_dy_img))}" download>画像をダウンロード</a><br><br>

    <h3>CSVデータ</h3>
    <a href="{url_for('serve_result_file', filename=os.path.basename(csv_file))}" download>CSVファイルをダウンロード</a><br><br>

    <p><a href="/">← もう一度アップロード</a></p>
    '''

@app.route('/uploads/<path:filename>')
def serve_upload_file(filename):
    # 永続保存したアップロードファイルをダウンロード可能にする
    return send_from_directory(UPLOAD_FOLDER, filename, as_attachment=True)

@app.route('/results/<path:filename>')
def serve_result_file(filename):
    return send_from_directory(RESULT_FOLDER, filename, as_attachment=True)


# ---------- ここから下は既存の process_video 関数 ----------
def process_video(video_path, base_filename, hand='right'):
    mp_pose = mp.solutions.pose.Pose()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    x_list, y_list, timestamps = [], [], []
    frame_idx = 0
    images = []  # GIF用フレーム

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = mp_pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            wrist = results.pose_landmarks.landmark[
                mp.solutions.pose.PoseLandmark.RIGHT_WRIST if hand=='right' else mp.solutions.pose.PoseLandmark.LEFT_WRIST
            ]
            x_list.append(wrist.x * width)
            y_list.append(wrist.y * height)
        else:
            x_list.append(0.0)
            y_list.append(0.0)

        timestamps.append(frame_idx / fps)
        frame_idx += 1

        # GIF用フレーム作成
        trail_time = 0.5
        recent_idx = [i for i, t in enumerate(timestamps) if timestamps[-1]-t <= trail_time]
        fig, ax = plt.subplots(figsize=(4,4))
        ax.plot(np.array(x_list)[recent_idx], np.array(y_list)[recent_idx], '-o', color='blue', markersize=3)
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_aspect('equal')
        ax.axis('off')
        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        img = np.asarray(buf, dtype=np.uint8)
        images.append(img)
        plt.close(fig)

    cap.release()
    mp_pose.close()

    x_array = np.array(x_list)
    y_array = height - np.array(y_list)
    t_array = np.array(timestamps)

    base = base_filename.rsplit('.',1)[0] + f"_{hand}"
    scatter_img = os.path.join(RESULT_FOLDER, f'{base}_scatter.png')
    gif_img = os.path.join(RESULT_FOLDER, f'{base}_trajectory.gif')
    csv_file = os.path.join(RESULT_FOLDER, f'{base}.csv')
    time_y_img = os.path.join(RESULT_FOLDER, f'{base}_time_y.png')
    time_dy_img = os.path.join(RESULT_FOLDER, f'{base}_time_dy.png')

    # 散布図
    plt.figure(figsize=(6,6))
    plt.plot(x_array, y_array, '-o', markersize=2)
    plt.xlim(0, width)
    plt.ylim(0, height)
    plt.gca().set_aspect('equal')
    plt.title(f'{hand.title()} Wrist Trajectory')
    plt.xlabel('X [px]')
    plt.ylabel('Y [px]')
    plt.tight_layout()
    plt.savefig(scatter_img)
    plt.close()

    # 時間 vs Y
    plt.figure(figsize=(8,4))
    plt.plot(t_array, y_array, '-')
    plt.xlabel('Time [s]')
    plt.ylabel('Y [px]')
    plt.title(f'{hand.title()} Wrist Y vs Time')
    plt.tight_layout()
    plt.savefig(time_y_img)
    plt.close()

    # 時間 vs dY/dt
    dy = np.gradient(y_array, t_array)
    plt.figure(figsize=(8,4))
    plt.plot(t_array, dy, '-')
    plt.xlabel('Time [s]')
    plt.ylabel('dY/dt [px/s]')
    plt.title(f'{hand.title()} Wrist Velocity (Y)')
    plt.tight_layout()
    plt.savefig(time_dy_img)
    plt.close()

    # GIF
    imageio.mimsave(gif_img, images, fps=fps, loop=0)

    # CSV
    df = pd.DataFrame({'time[s]': t_array, 'X[px]': x_array, 'Y[px]': y_array, 'dY[px/s]': dy})
    df.to_csv(csv_file, index=False)

    return scatter_img, gif_img, csv_file, time_y_img, time_dy_img

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT',5000)), debug=False)