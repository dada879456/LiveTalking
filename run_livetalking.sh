python app.py `
  --avatar_id wav2lip256_avatar1 `
  --model wav2lip `
  --tts generate_audio `
  --llm_provider dify `
  --dify_base_url http://localhost `
  --dify_api_key app-uzufm6EUEIjCu67kQUIRKQaJ `
  --custom_tts_url http://120.24.21.154:6061/generate_audio `
  --custom_tts_uid pre `
  --custom_tts_timbre pre_0513026 `
  --transport window


python app.py `
  --avatar_id wav2lip256_avatar1 `
  --model wav2lip `
  --tts bailian_cosyvoice `
  --cosyvoice_model cosyvoice-v2 `
  --cosyvoice_voice longxiaochun_v2 `
  --cosyvoice_format PCM_16000HZ_MONO_16BIT `
  --cosyvoice_sample_rate 16000 `
  --cosyvoice_api_key sk-61f99c824c3e4930a93d1678a49e5df4 `
  --llm_provider dify `
  --dify_base_url http://localhost `
  --dify_api_key app-uzufm6EUEIjCu67kQUIRKQaJ `
  --transport webrtc