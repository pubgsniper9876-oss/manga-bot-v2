# @Manganangabot — Complete A-to-Z Setup (2-Pass No-API)

## Files in this package
- `bot.py` — Main Telegram bot (24/7 mode, 6h auto-restart)
- `ct_cli.py` — Comic-Translate engine (RT-DETR-v2 + OCR + LaMa Inpainting + Render)
- `.github/workflows/main.yml` — GitHub Actions server workflow
- `.gitignore` — Ignores temporary runtime/cache files
- `bot_data/fonts/` — Custom comic fonts folder (.ttf / .otf)
- `bot_data/prompts/user_prompts.json` — Default Hinglish/Roman Urdu prompts
- `bot_data/prompts/system_prompts.json` — Default system prompt
- `bot_data/user_settings.json` — User settings storage

## GitHub Secrets Required (4 Secrets)
Repo -> Settings -> Secrets and variables -> Actions:
1. `API_ID`
2. `API_HASH`
3. `BOT_TOKEN`
4. `AUTHORIZED_USERS`
