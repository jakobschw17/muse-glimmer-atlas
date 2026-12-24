# Glimmer Atlas

[Open the interactive atlas](https://jakobschw17.github.io/muse-glimmer-atlas/)

Explore Muse Glimmer 1.5 30B in a 3D walkthrough built with React, TypeScript, Three.js and Vite. Choose a token, scrub through one operation, or open a decoder layer to see how attention and the feed-forward network transform its state.

## Explore

- Drag to orbit and scroll or pinch to zoom. Select a label to inspect a component.
- Press Space to pause or resume and use the arrow keys to step. Press F for focus mode and ? for the field guide.
- On a phone, use the arrows around the step title and the inspector button at the top right of the figure.

Replay uses illustrative traces. The vector, attention and tensor samples are synthesized for teaching. Live mode streams text from a user-configured OpenAI-compatible endpoint. Internal model states remain illustrative. Only use a trusted endpoint that allows requests from the site's origin. The public website does not host model weights or an inference service.

## Run locally

Use Node.js 22 and a browser with WebGL 2 enabled.

```sh
npm ci
npm run dev
```

Run `npm run build` to type-check and generate the static site in `dist/`. Use `npm run preview` to preview it locally. Pushes to `main` build and deploy to GitHub Pages via GitHub Actions.
