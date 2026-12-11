# How to Make Your Lahore Smart City App "LIVE" Online (Free)

You have **three ways** to make this project live for your teacher, classmates, or viva evaluation:

---

## Option 1: Host Live 24/7 on Streamlit Community Cloud (Recommended & Free)
Anyone can open your live `https://your-app.streamlit.app` link from any laptop or phone — no Python install needed!

1. **Create a free GitHub account** (if you don't have one) and create a new repository (e.g., `lahore-smart-city-ai`).
2. **Upload the contents of `AI_Smart_City_/`** to that GitHub repository (make sure `app.py`, `requirements.txt`, `.streamlit/config.toml`, `data/traffic_data.csv`, `database/`, and `modules/` are in the repo root).
3. Go to **https://share.streamlit.io** and sign in with GitHub.
4. Click **"Create app"** → **"Yup, I have an app"** (or **"Deploy a public app from GitHub"**):
   - **Repository:** `your-username/lahore-smart-city-ai`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy!**
   - Streamlit Cloud installs `requirements.txt`, initializes `smart_city.db`, auto-imports `data/traffic_data.csv`, and gives you a live public URL in ~2 minutes!

> **Note:** On Streamlit Community Cloud, SQLite edits reset whenever the free container restarts, while all 5,000 Lahore traffic records and demo login accounts (`admin / Admin@123`, `officer / Officer@123`) automatically re-initialize cleanly on startup.

---

## Option 2: Share Live on Classroom / University Wi-Fi (Local Network)
If your laptop and your teacher's laptop are on the same Wi-Fi/hotspot:
```powershell
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
Streamlit will print a **Network URL** (e.g., `http://192.168.1.15:8501`). Anyone on the same Wi-Fi can open that URL in their browser!

---

## Option 3: Instant Temporary Public Link from Your Laptop (No GitHub Needed)
If you want a quick temporary public HTTPS URL straight from your laptop during a viva:
1. Run Streamlit locally:
   ```powershell
   python -m streamlit run app.py --server.port 8501
   ```
2. In a second terminal, expose port `8501` using **Cloudflare Tunnel** (free, no account needed):
   ```powershell
   winget install Cloudflare.cloudflared
   cloudflared tunnel --url http://localhost:8501
   ```
   It immediately prints a live `https://....trycloudflare.com` URL you can share!
