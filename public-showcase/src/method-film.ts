const halfFrame = 1 / (2 * 24);
const chapterHint = "Each chapter pauses on its final frame.";

export function initMethodFilm(): void {
  const section = document.querySelector<HTMLElement>("#method-walkthrough")!;
  const video = section.querySelector("video")!;
  const play = section.querySelector<HTMLButtonElement>("[data-play-method]")!;
  const playFull = section.querySelector<HTMLButtonElement>("[data-play-full-method]")!;
  const timeline = section.querySelector<HTMLElement>("[data-method-chapters]")!;
  const status = timeline.querySelector<HTMLElement>("[data-method-playback-status]")!;
  const chapters = [...timeline.querySelectorAll<HTMLButtonElement>("[data-chapter-start]")]
    .map(button => ({
      button, time: Number(button.dataset.chapterStart),
      title: button.querySelector("[data-chapter-title]")!.textContent,
    }));
  let active: HTMLButtonElement | undefined;
  let selectedChapter: number | undefined;
  let frameRequest: number | undefined;

  function endTime(index: number) {
    return chapters[index + 1]?.time ?? video.duration;
  }

  function announce(message: string) {
    if (status.textContent !== message) status.textContent = message;
  }

  function markChapter() {
    const next = chapters.findIndex(chapter => chapter.time > video.currentTime);
    const current = chapters[(next < 0 ? chapters.length : next) - 1].button;
    if (current === active) return;
    active?.removeAttribute("aria-current");
    current.setAttribute("aria-current", "step");
    active = current;
  }

  function start(focusPlayer: boolean) {
    video.controls = true;
    play.hidden = true;
    if (focusPlayer) video.focus({ preventScroll: true });
    void video.play().catch(() => {
      if (!video.paused) return;
      announce("Playback could not start. Try Play full walkthrough.");
      play.hidden = false;
      if (focusPlayer) play.focus({ preventScroll: true });
    });
  }

  function syncPlayback() {
    if (selectedChapter !== undefined && !video.seeking) {
      // Seek to the middle of the last frame of the 24 fps stage, before the cut.
      const lastFrame = endTime(selectedChapter) - halfFrame;
      if (video.currentTime >= lastFrame) {
        const { title } = chapters[selectedChapter];
        selectedChapter = undefined;
        video.pause();
        video.currentTime = lastFrame;
        announce("Paused after " + title + ".");
      }
    }
    markChapter();
    if (selectedChapter !== undefined && !video.paused && frameRequest === undefined) {
      frameRequest = requestAnimationFrame(() => {
        frameRequest = undefined;
        syncPlayback();
      });
    }
  }

  function startFull(focusPlayer: boolean) {
    selectedChapter = undefined;
    video.currentTime = 0;
    announce("Playing the full walkthrough.");
    start(focusPlayer);
  }

  video.controls = false;
  play.hidden = false;
  timeline.hidden = false;
  play.addEventListener("click", () => startFull(true));
  playFull.addEventListener("click", () => startFull(false));
  for (const [index, { button, time }] of chapters.entries()) {
    button.addEventListener("click", () => {
      selectedChapter = index;
      playFull.hidden = false;
      video.currentTime = time;
      announce(chapterHint);
      markChapter();
      start(false);
      syncPlayback();
    });
  }
  video.addEventListener("playing", () => {
    if (selectedChapter === undefined && status.textContent.startsWith("Paused after ")) {
      announce("Continuing the walkthrough.");
    }
    syncPlayback();
  });
  video.addEventListener("seeking", () => {
    if (selectedChapter === undefined) return;
    if (video.currentTime < chapters[selectedChapter].time || video.currentTime >= endTime(selectedChapter)) {
      selectedChapter = undefined;
      announce("Chapters pause on their final frame.");
    }
  });
  for (const event of ["timeupdate", "seeked", "ended"]) video.addEventListener(event, syncPlayback);
  markChapter();
}
