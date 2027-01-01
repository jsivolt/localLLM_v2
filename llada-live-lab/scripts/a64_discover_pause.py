"""Discovery: what does the astream v1 stream look like across one playback pause? Headers only; payload is never stored."""
import sys,json,time,struct,threading;sys.path.insert(0,'.')
import requests, soundfile as sf
from camera_audio_bridge.camera_mcp_client import *
from camera_audio_bridge.audio_codec import pcm24k_to_clip
cl=CameraMCPClient("http://192.168.1.137:8766","~/.mcp/mjsxj02cm"); cl2=CameraMCPClient("http://192.168.1.137:8766","~/.mcp/mjsxj02cm")
tok=open('/home/sihot/.mcp/mjsxj02cm').read().strip()
x,_=sf.read("a63_audio/zh_07.wav",dtype="float32");clip=cl2.upload(pcm24k_to_clip(x).alaw)["clip_id"]
st=cl.call_tool("start_audio_stream",{"max_duration_s":60,"connect_timeout_s":20});print("start",st["stream_id"])
g=requests.get(st["audio_stream_url"],headers={"Authorization":"Bearer "+tok},stream=True,timeout=(3,10))
log=[];buf=b"";t0=time.monotonic();events=[]
def reader():
    global buf
    try:
        for ch in g.iter_content(chunk_size=None):
            buf+=ch; 
            while len(buf)>=24:
                f=struct.unpack("<HBBHHIIII",buf[:28]) if False else None
                m,ty,fl,ep,ln,seq,ms,pts,aux=struct.unpack("<HBBHHIIII",buf[:24]+b"") if False else (None,)*9
                h=struct.unpack("<HBBHHIIII",buf[:24]) if len(buf)>=24 and False else None
                m,ty,fl,ep,ln=struct.unpack("<HBBHH",buf[:8]);seq,ms,pts,aux=struct.unpack("<IIII",buf[8:24])
                if len(buf)<24+ln:break
                log.append((round(time.monotonic()-t0,3),ty,fl,ep,ln,seq,ms,pts,aux,buf[24:24+ln].hex() if ty!=1 else ''));buf=buf[24+ln:]
        events.append(("eof",round(time.monotonic()-t0,3)))
    except Exception as e: events.append(("exc",repr(e),round(time.monotonic()-t0,3)))
th=threading.Thread(target=reader);th.start()
time.sleep(2.0)
print("play",cl2.call_tool("play_audio",{"clip_id":clip}) if False else cl.call_tool("play_audio",{"clip_id":clip}),round(time.monotonic()-t0,2))
for i in range(30):
    time.sleep(0.2)
    s=cl.call_tool("get_audio_stream_status")
    if i%5==0: print(round(time.monotonic()-t0,2),s["state"],s["epoch"],s["client_connected"],s["playback_pauses"]["count"],s["playback_pauses"]["resumes"],cl.call_tool("get_audio_status")["playback_state"])
time.sleep(2)
s=cl.call_tool("get_audio_stream_status");print(json.dumps({k:s[k] for k in("state","epoch","client_connected","client_connects","client_drops","frames","helper","playback_pauses","last_error")}))
g.close();th.join(5);print(events)
prev=None
for r in log:
    if prev is None or r[1]!=1 or r[2]!=0 or r[3]!=prev[3] or r[5]!=prev[5]+1 and r[1]==1:
        print("REC",r)
    prev=r
print("total records",len(log),"types",{t:sum(1 for r in log if r[1]==t) for t in set(r[1] for r in log)})
cl.call_tool("stop_audio_stream")
