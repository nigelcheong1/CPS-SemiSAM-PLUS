# Repository access and maintenance

Examiners can open the public repository and use **Code → Download ZIP** for local setup. Maintainers who publish and update the website need write access. [GitHub repository](https://github.com/nigelcheong1/CPS-SemiSAM-PLUS) · [Quick start](../README.md#quick-start)

The original 22 specialist weights are part of this submission so a ZIP and a regular Git clone each include them. Preserve the checkpoint hashes and the frozen source bytes when updating the showcase. Keep new training checkpoints and local volumes outside the tracked paths.

Edit the public showcase source on `main`. GitHub Pages serves the generated website from the root of `gh-pages`. Use the publish command after updating the source on `main`. [Build and deployment instructions](../public-showcase/README.md#publish-on-github-pages)
