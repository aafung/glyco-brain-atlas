# Putting Glyco Brain Atlas online (GitHub Pages + your own domain)

The website is the `atlas_demo/` folder: plain HTML, JavaScript and data files, with no server code.
GitHub Pages hosts it for free. The included workflow (`.github/workflows/pages.yml`) republishes the
site every time you push to the `main` branch.

---

## Before you start: public or private repository?

- **GitHub Free:** Pages only works from a **public** repository. Anyone could then read every file in
  it, including the password check in `index.html` and the photos.
- **GitHub Pro / Team** (or an education upgrade, if Yale gives you one): Pages works from a
  **private** repository, so the source stays hidden. The published website itself is still reachable
  by anyone who has the URL. The password page is what stops casual visitors.

If you use a public repository, leave out anything you don't want public. `.gitignore` already
excludes `ccf_raw/` and `images/`, but **check two files in the project folder before pushing**:
`3D_mouse_brain_slices_to_viewer (1).ipynb` and `tony_seg_missed_nucs.py`. Move them out of the
folder, or add them to `.gitignore`.

---

## 1. Create the repository on GitHub

1. Go to https://github.com/new
2. Repository name: for example `glyco-brain-atlas`
3. Choose Public or Private (see above). **Don't** add a README, .gitignore or license, since this
   folder already has its own.
4. Click **Create repository** and keep the page open; it shows your repository URL.

## 2. Push this folder to GitHub (PowerShell)

Replace `YOUR-USERNAME` with your GitHub username. Run these one at a time:

```powershell
cd "D:\Dropbox\Fung Lab\glyco_brain"
```
```powershell
git init -b main
```
```powershell
git add .
```
```powershell
git status
```
Read the `git status` list and make sure only the files you want are included. Then:
```powershell
git commit -m "Glyco Brain Atlas site"
```
```powershell
git remote add origin https://github.com/YOUR-USERNAME/glyco-brain-atlas.git
```
```powershell
git push -u origin main
```
The first push opens a browser window so you can sign in to GitHub.

> Dropbox tip: git works inside Dropbox, but don't commit from two computers at the same time
> while Dropbox is still syncing the `.git` folder.

## 3. Turn on GitHub Pages

1. On the repository page, go to **Settings → Pages**.
2. Under **Build and deployment → Source**, choose **GitHub Actions**.
3. Open the **Actions** tab. The "Deploy site to GitHub Pages" run should start, or you can start it
   with **Run workflow**. Wait for the green check (about one minute).
4. The site is now at `https://YOUR-USERNAME.github.io/glyco-brain-atlas/`. Open it, enter the
   password, and check that it works.

## 4. Connect your custom domain

First decide which address you want:

- **A subdomain** such as `atlas.yourdomain.com` (simplest; recommended if the main domain is used
  for something else), or
- **The bare domain** `yourdomain.com` (plus `www.yourdomain.com`).

### 4a. Verify the domain with GitHub (prevents domain takeover; do this first)

1. Click your profile picture → **Settings → Pages** (your *account* settings, not the repository's).
2. Click **Add a domain**, enter `yourdomain.com`, and GitHub shows a **TXT record**.
3. Add that TXT record at your domain registrar (the company you bought the domain from), then
   click **Verify**. DNS changes can take anywhere from a few minutes to a few hours.

### 4b. Add DNS records at your registrar

Open your registrar's DNS settings page (often called "DNS", "Manage DNS" or "Advanced DNS").

**For a subdomain (`atlas.yourdomain.com`):**

| Type  | Host / Name | Value                    |
|-------|-------------|--------------------------|
| CNAME | `atlas`     | `YOUR-USERNAME.github.io` |

**For the bare domain (`yourdomain.com`):** add all of these, and delete any existing A/AAAA
records for `@` (for example, a registrar "parking" page):

| Type  | Host / Name | Value                    |
|-------|-------------|--------------------------|
| A     | `@`         | `185.199.108.153`        |
| A     | `@`         | `185.199.109.153`        |
| A     | `@`         | `185.199.110.153`        |
| A     | `@`         | `185.199.111.153`        |
| AAAA  | `@`         | `2606:50c0:8000::153`    |
| AAAA  | `@`         | `2606:50c0:8001::153`    |
| AAAA  | `@`         | `2606:50c0:8002::153`    |
| AAAA  | `@`         | `2606:50c0:8003::153`    |
| CNAME | `www`       | `YOUR-USERNAME.github.io` |

(The CNAME value is your username's `github.io` address, without the repository name.)

### 4c. Tell GitHub about the domain

1. Repository **Settings → Pages → Custom domain**: type `atlas.yourdomain.com` (or
   `yourdomain.com`) and click **Save**.
2. Wait for the "DNS check successful" message.
3. Tick **Enforce HTTPS**. If the box is greyed out, GitHub is still issuing the certificate; check
   again in 15–60 minutes.

Your site is now live at `https://atlas.yourdomain.com` (or your bare domain).

---

## Updating the site later

After editing anything in `atlas_demo/`:

```powershell
cd "D:\Dropbox\Fung Lab\glyco_brain"
```
```powershell
git add .
```
```powershell
git commit -m "Describe the change"
```
```powershell
git push
```
GitHub republishes automatically, usually within a minute. If the old version still shows, do a
hard refresh (Ctrl+F5).

## Changing the password

The page stores only a SHA-256 hash of the password. To change it, compute the new hash:

```powershell
$p = 'your-new-password'; -join ([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($p)) | ForEach-Object { $_.ToString('x2') })
```

Paste the output over the `HASH = '…'` value near the bottom of `atlas_demo/index.html`, then commit
and push. Anyone who unlocked the old version needs to enter the new password.

## How strong is the password page?

It keeps out people who just stumble on the link, and `noindex` keeps search engines from listing
the site. It is **not** real access control. GitHub Pages can't require a login, so someone
determined who reads the page source, or guesses a file path such as `img/lab.jpg`, can still get
the files.

For real protection later (for example, before you load unpublished imaging data), host the same
folder on **Cloudflare Pages**, which connects to the same GitHub repository and supports private
repositories on its free plan. Then put **Cloudflare Access** (free for up to 50 users) in front of
it, so visitors must sign in with an approved email, such as anyone `@yale.edu`. Your custom domain
moves to Cloudflare DNS in that setup. Once Access is in place, you can remove the password page.

## Credits to keep

The site uses Allen CCFv3 anatomy. Keep the Allen Institute attribution shown in the side panel and
on the About page.
