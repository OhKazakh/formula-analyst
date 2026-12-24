// Without this file, or with reduced motion on, the page shows its finished state.
gsap.matchMedia().add("(prefers-reduced-motion: no-preference)", () => {
  const lap = document.querySelector(".lap"), car = document.querySelector(".car");
  const length = lap.getTotalLength();
  const at = { lap: 0 };
  const draw = () => {
    const { x, y } = lap.getPointAtLength(at.lap * length);
    lap.style.strokeDashoffset = 1 - at.lap; // gsap.set would round this to whole pixels
    gsap.set(car, { attr: { cx: x, cy: y } });
  };
  lap.style.strokeDasharray = 1;
  draw();
  gsap.set(car, { visibility: "visible" });

  // One lap as the page opens, which the scroll then winds back as the hero leaves.
  gsap.to(at, {
    lap: 1, duration: 2.4, ease: "power2.inOut", onUpdate: draw,
    onComplete: () => gsap.fromTo(at, { lap: 1 }, {
      lap: 0, ease: "none", onUpdate: draw, immediateRender: false,
      scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: 0.5 },
    }),
  });

  // Each screenshot is uncovered from the left as it scrolls in, like a lap being drawn.
  gsap.utils.toArray(".feature").forEach(feature => {
    gsap.timeline({ scrollTrigger: { trigger: feature, start: "top 75%" }, defaults: { ease: "power3.out" } })
      .from(feature.querySelector("img"), { clipPath: "inset(0% 100% 0% 0% round 0.8rem)", duration: 0.9 })
      .from(feature.querySelectorAll("h2, p, a"), { y: 24, opacity: 0, duration: 0.5, stagger: 0.08 }, 0.1);
  });

  return () => gsap.set([lap, car], { clearProps: "all" });
});
