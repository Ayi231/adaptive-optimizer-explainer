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

## View it

**[ayi231.github.io/adaptive-optimizers](https://ayi231.github.io/adaptive-optimizers/)**
