import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, Response
from huggingface_hub import InferenceClient

app = FastAPI()

HTML = """
<html lang="hi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhotoMotion AI</title>
<style>
body{background:#17132e;color:white;font-family:Arial;text-align:center;padding:35px}
.box{max-width:500px;margin:40px auto;background:#29214a;padding:25px;border-radius:20px}
input,textarea,button{width:100%;padding:13px;margin:12px 0;box-sizing:border-box;border-radius:10px}
button{background:#a58aff;border:0;font-weight:bold;cursor:pointer}
</style>
</head>
<body>
<h1>✨ PhotoMotion AI</h1>
<p>अपनी फोटो को AI वीडियो में बदलें</p>
<div class="box">
<form id="f">
<input type="file" name="image" accept="image/*" required>
<textarea name="prompt">इस फोटो में प्राकृतिक हलचल जोड़ें।</textarea>
<button id="b">वीडियो बनाएँ</button>
</form>
<p id="status"></p>
<video id="v" controls style="width:100%;display:none"></video>
</div>
<script>
document.getElementById('f').onsubmit=async e=>{
e.preventDefault();
let s=document.getElementById('status');
let b=document.getElementById('b');
b.disabled=true;s.innerText='वीडियो बन रहा है, कृपया इंतजार करें...';
try{
let r=await fetch('/generate',{method:'POST',body:new FormData(e.target)});
if(!r.ok){let d=await r.json();throw Error(d.error||'समस्या आई');}
let url=URL.createObjectURL(await r.blob());
let v=document.getElementById('v');v.src=url;v.style.display='block';
s.innerText='आपका वीडियो तैयार है!';
}catch(err){s.innerText=err.message;}
b.disabled=false;
};
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML

@app.post("/generate")
async def generate(image: UploadFile = File(...),
                   prompt: str = Form("Make this photo come alive.")):
    token = os.getenv("HF_TOKEN")
    if not token:
        return {"error": "Server par HF_TOKEN set nahi hai."}

    try:
        client = InferenceClient(
            provider=os.getenv("HF_PROVIDER", "auto"),
            api_key=token
        )
        data = await image.read()
        video = client.image_to_video(
            image=data,
            prompt=prompt,
            model=os.getenv("HF_MODEL", "Wan-AI/Wan2.2-TI2V-5B")
        )
        return Response(content=video, media_type="video/mp4")
    except Exception as e:
        return {"error": str(e)}
