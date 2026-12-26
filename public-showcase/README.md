# Public CPS-SemiSAM+ showcase

This folder builds the public GitHub Pages site. It includes the five precomputed cases, their MRI slices and masks, and the 3D overlays for the selectable models. Node.js and a browser are enough to build and preview it. [Open the published site](https://nigelcheong1.github.io/CPS-SemiSAM-PLUS/)

## Build and preview

1. Install Node.js 24. On GitHub, select **Code → Download ZIP** and extract it. Open a terminal in the extracted repository folder. [Node.js downloads](https://nodejs.org/en/download)
2. In Windows PowerShell, build the site and start the preview.

   ```powershell
   cd public-showcase
   npm.cmd ci
   npm.cmd run build
   npm.cmd run preview
   ```

3. Open the preview and select **Explore examples → Open comparison → Open 3D view**. Press **Ctrl+C** when you finish. [Preview at port 4175](http://127.0.0.1:4175/#explore)

Use `npm` in place of `npm.cmd` on Linux or macOS. The generated website is in `dist/`.

If Vite reports that port 4175 is already in use, run `npm.cmd run preview -- --port 4176` (or use `npm` on Linux or macOS). If 4176 is also busy, choose another free port and open the address Vite prints. [Preview at port 4176](http://127.0.0.1:4176/#explore)

## Publish on GitHub Pages

You need Git, Node.js 24, and write access to the repository. Clone the repo for publishing so the deploy command can find its Git remote. Use your own repository URL if you are publishing a fork.

```powershell
git clone https://github.com/nigelcheong1/CPS-SemiSAM-PLUS.git
cd CPS-SemiSAM-PLUS
git switch main
git pull --ff-only
cd public-showcase
npm.cmd ci
npm.cmd run deploy
```

`npm run deploy` builds the website, includes `.nojekyll`, and publishes the contents of `dist/` to `gh-pages` on `origin`. If Git prompts for authentication, sign in with the GitHub account that has write access. If Git reports a missing author identity, set your name and verified GitHub email for this checkout with `git config user.name "Your Name"` and `git config user.email "YOUR_GITHUB_EMAIL"`, then retry.

On GitHub, open the repository and go to **Settings → Pages**. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select **gh-pages** and **/ (root)**, then click **Save**. This is a one-time setting. After the Pages deployment completes, click **Visit site** and open a case through the 3D view. For subsequent updates, push the source changes to `main`, then run the deploy command from that checkout. [GitHub Pages publishing settings](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## Source and assets

- `src/` and `index.html` contain the editable viewer and controls.
- `public/examples/catalogue.json` lists the cases. Each case folder includes the manifest, slice images and model meshes needed to rebuild the site.
- `public/credits.txt` records data and asset attributions. The live upload samples and training data have separate access instructions. [Asset credits](public/credits.txt) · [Live upload samples](../samples/README.md)
