# Put the Smart City app online with Render (free)

You will get a link like `https://lahore-smart-city-ai.onrender.com`
that anyone can open from any phone or laptop.

## Part A - Put the code on GitHub

1. Make a free account at https://github.com
2. Click **New repository**. Name it `lahore-smart-city-ai`. Choose **Public**. Click **Create repository**.
3. Click **uploading an existing file**.
4. Open the `AI_Smart_City_` folder on your computer. Select EVERYTHING INSIDE it
   (not the folder itself) and drag it into the GitHub page.
5. Click **Commit changes**.

CHECK: on the repository's first page you must see `app.py` and `requirements.txt`
directly. If you only see a folder called `AI_Smart_City_`, the files are one level
too deep - delete the repository and upload again, this time the files inside the folder.

## Part B - Deploy on Render

1. Go to https://render.com and **Sign up with GitHub**.
2. Click **New +** -> **Web Service**. Pick your `lahore-smart-city-ai` repository.
3. Fill in:
   - **Language:** Python 3
   - **Branch:** main
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - **Instance Type:** Free
4. Open **Environment Variables** -> **Add**:
   - Key: `PYTHON_VERSION`   Value: `3.12`
5. Click **Create Web Service**. Wait 5-10 minutes while it builds.
6. When the log says the service is live, click the link at the top of the page. Done!

Login: `admin / Admin@123`  or  `officer / Officer@123`

## Good to know

- Free Render apps go to sleep after ~15 minutes with no visitors. The first
  visit afterwards takes about a minute to wake up. Open the link yourself a few
  minutes before your viva.
- Free apps restart now and then, and the database goes back to its original
  state (the 5,000 traffic records and the two demo accounts always come back).
- Updating later: change a file on GitHub and Render redeploys by itself.
