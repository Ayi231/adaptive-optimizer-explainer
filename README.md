# Adaptive Optimizers

A scroll-driven explainer that answers one question: *if the negative gradient points steepest downhill, why do Momentum and Adam sometimes step in another direction?*

- **Title screen:** the title sits beside the story's figure, which plays a slow 30-second idle loop of the story's own race: as the three optimizers make their way down, the flat map gradually tilts up into the 3D bowl, then settles back to the map as their paths fade. On the title screen the landscape's edges fade softly into the page; the fade lifts as the story begins. Scrolling eases that same figure into the story's first view, so there is no break between the title and the story.
- **Story (scrollytelling):** a sticky figure starts as a flat 2D contour map. As you scroll, it lifts into a 3D loss landscape and then shows Gradient Descent, Momentum and Adam one at a time. Each section's explanation stays on screen while you scroll through it. The animation follows the scroll position, so scrolling back plays it in reverse, and the camera turns a little from section to section.
- **Lab:** three synchronized 3D plots, one per optimizer. Click anywhere on a bowl or its floor map to move the shared start, drag to rotate, and zoom in or out (all three plots zoom together). **Enlarge** makes one plot large with the other two beside it. Four preset buttons choose what to explore: free play or one of three guided experiments (Zigzag, History, Rotation). Each preset translates its settings into plain words, explains why the effect happens, and says what to look for.

Every surface, path and arrow is computed live from the update equations using the analytic gradient. The site is plain HTML, CSS and JavaScript. The 3D view is a small built-in Canvas renderer, so there are no libraries, no CDN, no build step and no backend, and it works offline.

```
index.html   page structure and teaching copy
styles.css   layout and scrollytelling rules
script.js    optimizer math, 3D renderer, story, lab
```

## Run it locally

Double-click `index.html`. It works straight from the file system, and all paths are relative.

## Publish on GitHub Pages

1. Create a repository, for example `adaptive-optimizers`.
2. Put `index.html`, `styles.css`, `script.js` and `.nojekyll` in the repository root, then push:
   ```bash
   git init
   git add index.html styles.css script.js .nojekyll README.md
   git commit -m "Adaptive Optimizers explainer"
   git branch -M main
   git remote add origin https://github.com/<your-username>/adaptive-optimizers.git
   git push -u origin main
   ```
   You can also upload the files with **Add file → Upload files** on github.com.
3. On GitHub, open **Settings → Pages**. Under **Build and deployment**, choose **Deploy from a branch**, pick `main` and `/ (root)`, then click **Save**.
4. After a minute or two the site is live at `https://<your-username>.github.io/adaptive-optimizers/`.

To update the site, push new commits.

`.claude/launch.json` only starts a local preview server for the Claude desktop app. It isn't part of the site, so leave it out of the repository.

## Using it in class

- `index.html#lab` jumps straight to the lab. `#experiment-1`, `#experiment-2` and `#experiment-3` open a guided experiment.
- Pick an experiment with the preset buttons at the top of the lab. If the plots are below the fold when you pick one, it starts playing once they scroll into view.
- In the lab: click a bowl to set the start, drag to rotate, and use **Top view (2D)** to flatten all three plots into contour maps.
- Zoom: the **+** / **−** / **⤢** (fit) buttons on each plot, **Ctrl** + scroll (**⌘** + scroll on a Mac), or a two-finger pinch. A plain scroll wheel still scrolls the page. When zoomed in, Shift-drag (or any drag in top view) pans.
- **Enlarge** (next to each plot's title) gives that plot two thirds of the width; click **Side by side** to go back. It is offered on screens at least 1000 px wide.
- Keys: **Space** plays or pauses, **N** steps and **R** resets. With a plot focused, the arrow keys move the start (Shift for bigger moves), `+` `−` zoom, `0` fits, `[` `]` rotate and `{` `}` tilt.
- On screens at least 1000 × 600 px the whole lab, from the preset buttons to the controls, fits in one screen; a long explanation scrolls inside its own column (a fade at the bottom shows there's more). Picking a preset scrolls the lab fully into view.
- On screens narrower than 1000 px the plots stack one per row.

## Model details

- Loss: L(θ) = ½ θᵀHθ with H = R(φ) diag(1, κ) R(φ)ᵀ. κ is the valley-narrowness slider and φ is the rotation slider. The start is stored in valley coordinates, so it rotates with the bowl.
- 3D height is the loss. The bowl is cut off at 1.5× the start's loss so its shape stays readable. The part of a wall that faces away from the camera is drawn see-through, so it never hides the valley or the paths.
- GD: Δθ = −ηg.
- Momentum: m ← βm + (1−β)g, Δθ = −ηm.
- Adam: m ← β₁m + (1−β₁)g, s ← β₂s + (1−β₂)g², m̂ = m/(1−∏β₁), ŝ = s/(1−β₂ᵗ), Δθ = −η m̂/(√ŝ+ε). It uses β₂ = 0.999 and ε = 10⁻⁸. ∏β₁ is the product of the β₁ values actually used.
- Every run starts with zero history. Reset, moving the start, κ changes and rotation all clear it. Changing η or β keeps it, and the preview updates without advancing the run.
