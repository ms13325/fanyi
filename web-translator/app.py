from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import dashscope
import requests
import numpy as np
import base64
import io
import time
import os

# 设置你的 API Key
dashscope.api_key = "sk-a012fd23f21342cabd468fc625a27c01"  

app = Flask(__name__)
CORS(app)

# 临时存储音频文件路径
TEMP_DIR = "temp_audio"
os.makedirs(TEMP_DIR, exist_ok=True)

# 全局变量保存结果
last_result = {
    "transcription": "",
    "english": "",
    "japanese": "",
    "tts_en_path": "",
    "tts_ja_path": ""
}

class MyCallback(dashscope.audio.asr.TranslationRecognizerCallback):
    def on_event(self, request_id, transcription_result, translation_result, usage):
        global last_result

        if transcription_result:
            last_result["transcription"] = transcription_result.text.strip()

        if translation_result:
            en_trans = translation_result.get_translation("en")
            ja_trans = translation_result.get_translation("ja")

            if en_trans:
                last_result["english"] = en_trans.text.strip()
            if ja_trans:
                last_result["japanese"] = ja_trans.text.strip()

            # 在语音段结束时生成 TTS
            if ja_trans and ja_trans.vad_pre_end:
                tts_text(ja_trans.text, "ja", "MeiMei")
            elif en_trans and en_trans.vad_pre_end:
                tts_text(en_trans.text, "en", "Cherry")

def tts_text(text, lang, voice_name):
    """调用 TTS HTTP API 生成语音并保存（替换旧SDK接口）"""
    try:
        output_path = os.path.join(TEMP_DIR, f"tts_{lang}_{int(time.time())}.wav")
        url = "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/qwen3-tts-flash"
        headers = {
            "Authorization": f"Bearer {dashscope.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "qwen3-tts-flash",
            "input": {"text": text},
            "parameters": {
                "voice": voice_name,
                "language_type": "Japanese" if lang == "ja" else "English"
            }
        }
        # 发送TTS请求
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code == 200:
            tts_result = response.json()
            if "result" in tts_result and "audio" in tts_result["result"]:
                # 解码Base64音频并保存
                audio_data = base64.b64decode(tts_result["result"]["audio"])
                with open(output_path, "wb") as f:
                    f.write(audio_data)
                # 保存路径
                if lang == "en":
                    last_result["tts_en_path"] = output_path
                elif lang == "ja":
                    last_result["tts_ja_path"] = output_path
        else:
            print(f"TTS请求失败: {response.text}")
    except Exception as e:
        print("TTS 失败:", e)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/translate", methods=["POST"])
def translate():
    global last_result
    # 重置结果
    last_result = {
        "transcription": "",
        "english": "",
        "japanese": "",
        "tts_en_path": "",
        "tts_ja_path": ""
    }

    audio_file = request.files.get("audio")
    print("🌟 收到了请求！")
    print("📁 收到的文件有：", request.files.keys())
    
    if not audio_file:
        return jsonify({"error": "没有收到音频"}), 400
    
    # 保存收到的音频用于调试
    audio_file.save("debug_audio.wav")
    print("✅ 成功保存录音文件！请检查项目文件夹里的 debug_audio.wav")

    try:
        # 直接读取原始WAV文件内容
        pcm_data = audio_file.read()
        print("✅ 直接使用原始WAV文件，跳过格式转换")
    except Exception as e:
        print(f"❌ 读取音频失败: {str(e)}")
        return jsonify({"error": f"音频读取失败: {str(e)}"}), 400

    # 启动实时翻译器
    callback = MyCallback()
    translator = dashscope.audio.asr.TranslationRecognizerRealtime(
        model="paraformer-real-time-v1",
        format="pcm",
        sample_rate=16000,
        transcription_enabled=True,
        translation_enabled=True,
        translation_target_languages=["en", "ja"],
        callback=callback
    )

    try:
        translator.start()
        chunk_size = 3200
        for i in range(0, len(pcm_data), chunk_size):
            chunk = pcm_data[i:i+chunk_size]
            translator.send_audio_frame(chunk)
            time.sleep(0.01)
        translator.stop()
    except Exception as e:
        return jsonify({"error": f"识别失败: {str(e)}"}), 500

    # 构造响应
    response = {
        "transcription": last_result["transcription"] or "未识别",
        "english": last_result["english"] or "无",
        "japanese": last_result["japanese"] or "无"
    }

    # 添加 TTS 音频链接
    if last_result["tts_en_path"]:
        response["tts_en_url"] = f"/audio?lang=en&t={int(time.time())}"
    if last_result["tts_ja_path"]:
        response["tts_ja_url"] = f"/audio?lang=ja&t={int(time.time())}"

    return jsonify(response)

@app.route("/audio")
def serve_audio():
    lang = request.args.get("lang")
    path = last_result.get(f"tts_{lang}_path")
    if not path or not os.path.exists(path):
        return "音频不存在", 404
    return send_file(path, mimetype="audio/wav")

if __name__ == "__main__":
    print("✅ templates 文件夹内容:", os.listdir("templates"))
    print("✅ static 文件夹内容:", os.listdir("static"))
    app.run(host="0.0.0.0", port=5000, debug=True)

