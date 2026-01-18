import subprocess
from pathlib import Path
from datetime import datetime, timezone, timedelta
TS='%Y%m%dT%H%M%SZ'
def record_clip(source, seconds:int, out_dir:str, basename:str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ts=datetime.now(timezone.utc).strftime(TS)
    out=Path(out_dir)/f"{ts}_{basename}.mp4"
    if isinstance(source,int):
        cmd=['ffmpeg','-y','-f','avfoundation','-framerate','30','-i',f'{source}:0','-pix_fmt','uyvy422','-t',str(seconds),'-vcodec','libx264','-preset','veryfast',str(out)]
    else:
        cmd=['ffmpeg','-y','-i',str(source),'-t',str(seconds),'-vcodec','libx264','-preset','veryfast',str(out)]
    try: subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    except Exception: pass
    return str(out)
def auto_prune(clips_dir:str, days:int=7, max_gb:float|None=None):
    p=Path(clips_dir); 
    if not p.exists(): return
    cutoff=datetime.now(timezone.utc)-timedelta(days=days)
    files=sorted(p.glob('*.mp4'))
    for f in files:
        try:
            ts=datetime.strptime(f.name.split('_')[0], TS).replace(tzinfo=timezone.utc)
            if ts<cutoff: f.unlink(missing_ok=True)
        except Exception: continue
    if max_gb is not None:
        files=sorted(p.glob('*.mp4'), key=lambda x:x.stat().st_mtime)
        total=sum(f.stat().st_size for f in files); limit=max_gb*(1024**3)
        while total>limit and files:
            f=files.pop(0); total-=f.stat().st_size; f.unlink(missing_ok=True)
