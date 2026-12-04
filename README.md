# YouTube Comment Sentiment App

React (Vite) frontend + FastAPI backend that runs your fine-tuned DistilBERT model.

## Folder structure (what must be where)

```
yt-sentiment-app/
├── README.md
├── .gitignore
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   ├── .env.example          <- copy to ".env" and add your YouTube API key
│   ├── .env                  <- YOU CREATE THIS (never share it)
│   └── model/                <- YOU PLACE YOUR FINE-TUNED MODEL FILES HERE
│       ├── config.json
│       ├── model.safetensors (or pytorch_model.bin)
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       ├── vocab.txt
│       └── special_tokens_map.json
└── frontend/
    ├── package.json
    ├── vite.config.js
    ├── index.html
    ├── .env.example          <- optional, only if backend is not on port 8000
    └── src/
        ├── main.jsx
        ├── App.jsx
        └── App.css
```

## Items you must add yourself

1. **Fine-tuned model files** from your Colab download (`yt-sentiment-distilbert.zip`).
   Unzip it and copy the files directly into `backend/model/`.
   `config.json` must be directly inside `model/`, not in a sub-folder.
2. **YouTube API key** in `backend/.env`:
   copy `backend/.env.example` to `backend/.env` and replace the placeholder.

## Install these first

- Python 3.9+ (check: `python --version`)
- Node.js 18+ (check: `node --version`)
- VS Code (optional but recommended)

## Run the backend (Terminal 1)

```bash
cd backend
python -m venv venv

# Windows (PowerShell):
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000/health. You should see `"model_loaded": true` and
`"youtube_key_configured": true`. Interactive API docs: http://localhost:8000/docs

## Run the frontend (Terminal 2)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173, paste a YouTube link and click Analyze.

## API

| Method | Path       | Body                                                       |
|--------|------------|------------------------------------------------------------|
| GET    | `/health`  | none                                                       |
| POST   | `/predict` | `{"text": "great video"}`                                  |
| POST   | `/analyze` | `{"url": "...", "max_comments": 200, "order": "relevance"}` |

## Troubleshooting

| Problem | Fix |
|---|---|
| Red banner "Cannot reach the backend" | Backend not running, or run it on port 8000. |
| "Model not found" | Model files are not directly inside `backend/model/`. |
| "YouTube API rejected the key" | Check `.env`, and enable **YouTube Data API v3** in Google Cloud Console. |
| "Comments are disabled" | That video has comments turned off; try another. |
| "quota exceeded" | The free quota is 10,000 units/day; try tomorrow or lower the comment count. |
| CORS error in browser console | Frontend must run on `localhost:5173`, or add its URL to `ALLOWED_ORIGINS` in `backend/.env`. |
| `pip install torch` is slow or huge | Normal (about 200 MB to 2 GB). CPU-only is enough for this app. |
| Model returns `LABEL_0/LABEL_1` instead of names | Your model was saved without label names; see the note below. |

**Label names note:** the Colab notebook saves `negative / neutral / positive`
in the model config, so labels display correctly. If you trained with a
different script, the API maps nothing automatically, so labels would show as
`label_0` etc. and the colored badges would not match.

## Notes

- Use the same `clean_text` logic as training. The backend already does this.
- Model predictions can be wrong on sarcasm and comments that depend on the video's context.
