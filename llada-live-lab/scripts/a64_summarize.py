import json,sys
d=json.load(open(sys.argv[1]));m=d['mic'];l=d['llada']
print({k:m[k] for k in ['records','data_frames','blocks','real_audio_ms','wall_s','listening_coverage','unexplained_gap_frames','contiguity','http_drops','reconnects','read_timeouts','resync_bytes','blocks_dropped_overflow','epoch_changes','stream_id_hash','epoch','last_seq']})
print({k:l[k] for k in ['frames_sent','real','synthetic_silence','injected','chunks','ws_errors','states','speeches','audio_packets','cancels','latency_ms_p50','latency_ms_p95','latency_ms_max']})
print(l['texts'][:6]);print(d['session']);print(d['tick_late_ms_p95'],d['tick_late_ms_max'],d['duration_s'],d['exception'])
