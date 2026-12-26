import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { Manifest, SurfaceKind } from "./viewer";

type SegmentationMesh = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;

const layers = [
  ["cps", "CPS-SemiSAM+", 0x73eac1],
  ["baseline", "SemiSAM+ baseline", 0x70b7f7],
  ["reference", "Expert label", 0xffca67],
] as const;

function openStage(
  host: HTMLElement, name: string, position: THREE.Vector3, signal: AbortSignal, onLoss: () => void,
  helpId = "live-3d-help",
) {
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("webgl2", { antialias: true, alpha: true });
  if (!context) throw new Error("WebGL 2 unavailable");
  const renderer = new THREE.WebGLRenderer({ canvas, context, antialias: true, alpha: true });
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(37, 1, .03, 12);
  camera.position.copy(position);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.minDistance = .55;
  controls.maxDistance = 3.8;
  controls.update();
  controls.saveState();
  scene.add(new THREE.HemisphereLight(0xe1f8ff, 0x536975, 2.15));
  const key = new THREE.DirectionalLight(0xfefff3, 2.25);
  key.position.set(-1, 2, 2);
  const rim = new THREE.DirectionalLight(0x95dce7, 1.4);
  rim.position.set(2, .8, -2);
  scene.add(key, rim);

  function render() {
    if (!signal.aborted) renderer.render(scene, camera);
  }

  const observer = new ResizeObserver(([entry]) => {
    const { width, height } = entry.contentRect;
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.7));
    renderer.setSize(width, height, false);
    // Tight canvases need a wider vertical field to keep the same horizontal framing.
    camera.aspect = width / height;
    camera.fov = camera.aspect < 1
      ? THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(37 / 2)) / camera.aspect))
      : 37;
    camera.updateProjectionMatrix();
    render();
  });
  canvas.tabIndex = 0;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", name);
  canvas.setAttribute("aria-describedby", helpId);
  canvas.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === "Home") {
      event.preventDefault();
      controls.reset();
      return;
    }
    const orbit = new THREE.Spherical().setFromVector3(camera.position);
    const step = Math.PI / 22;
    switch (event.key) {
      case "ArrowLeft": orbit.theta -= step; break;
      case "ArrowRight": orbit.theta += step; break;
      case "ArrowUp": orbit.phi -= step; break;
      case "ArrowDown": orbit.phi += step; break;
      case "+": case "=": orbit.radius *= .88; break;
      case "-": orbit.radius /= .88; break;
      default: return;
    }
    event.preventDefault();
    orbit.radius = THREE.MathUtils.clamp(orbit.radius, controls.minDistance, controls.maxDistance);
    camera.position.setFromSpherical(orbit.makeSafe());
    controls.update();
  });
  canvas.addEventListener("webglcontextlost", event => {
    event.preventDefault();
    onLoss();
  }, { signal });
  controls.addEventListener("change", render);
  host.append(canvas);
  observer.observe(host);
  signal.addEventListener("abort", () => {
    observer.disconnect();
    controls.dispose();
    scene.traverse(node => {
      if (node instanceof THREE.Mesh) {
        node.geometry.dispose();
        for (const material of ([] as THREE.Material[]).concat(node.material)) material.dispose();
      }
    });
    renderer.setAnimationLoop(null);
    renderer.dispose();
    renderer.forceContextLoss();
    canvas.remove();
  }, { once: true });
  function setRotation(active: boolean) {
    if (controls.autoRotate === active) return;
    controls.autoRotate = active;
    controls.autoRotateSpeed = 3.6;
    let last = 0;
    renderer.setAnimationLoop(active ? time => {
      const seconds = last ? Math.min((time - last) / 1000, .05) : 0;
      last = time;
      controls.update(seconds);
    } : null);
  }
  return { scene, render, setRotation, reset: () => controls.reset() };
}

async function readBuffer(url: string, signal: AbortSignal): Promise<ArrayBuffer> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("3D asset unavailable");
  return response.arrayBuffer();
}

function surfaceGeometry(buffer: ArrayBuffer): THREE.BufferGeometry {
  const header = new DataView(buffer);
  const vertices = header.getUint32(0, true);
  const indices = header.getUint32(4, true);
  const offset = 8 + vertices * 12;
  if (!vertices || !indices || indices % 3 !== 0 || offset + indices * 4 !== buffer.byteLength) {
    throw new Error("Invalid 3D surface");
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffer, 8, vertices * 3), 3));
  geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, offset, indices), 1));
  geometry.computeVertexNormals();
  return geometry;
}

function bindOpacity(
  input: HTMLInputElement, material: THREE.Material, render: () => void, signal: AbortSignal,
): void {
  const update = () => {
    material.opacity = input.valueAsNumber / 100;
    material.visible = material.opacity > 0;
    input.setAttribute("aria-valuetext", input.value + " percent");
    render();
  };
  input.addEventListener("input", update, { signal });
  update();
}

async function showHeart(
  figure: HTMLElement, opacity: HTMLInputElement | null, meshes: readonly SegmentationMesh[], signal: AbortSignal,
  feature?: { onLoss: () => void },
) {
  const caption = figure.querySelector<HTMLElement>("[data-heart-caption]")!;
  caption.textContent = "Opening whole-heart atlas…";
  try {
    const url = import.meta.env.BASE_URL + "anatomy/whole-heart.glb";
    const buffer = await readBuffer(url, signal);
    const atlas = (await new GLTFLoader().parseAsync(buffer, "")).scene;
    signal.throwIfAborted();
    const bounds = new THREE.Box3().setFromObject(atlas);
    const centre = bounds.getCenter(new THREE.Vector3());
    const size = bounds.getSize(new THREE.Vector3());
    const extent = Math.max(size.x, size.y, size.z);
    const atrium = atlas.getObjectByName("VH_M_left_cardiac_atrium");
    if (!atrium) throw new Error("Atlas left atrium unavailable");
    const cavity = new THREE.Box3().setFromObject(atrium, true);
    const cavityCentre = cavity.getCenter(new THREE.Vector3());
    const azimuth = Math.atan2(cavityCentre.x - centre.x, cavityCentre.z - centre.z) - .48;
    const facing = new THREE.Vector3(Math.sin(azimuth) * 1.65, .30, Math.cos(azimuth) * 1.65);
    const host = figure.querySelector<HTMLElement>("[data-heart-stage]")!;
    const stage = openStage(host, "Left atrial segmentation inside the transparent whole-heart atlas", facing, signal, () => {
      if (opacity) opacity.disabled = true;
      if (feature) feature.onLoss();
      else caption.textContent = "The whole-heart 3D guide is unavailable in this browser.";
    }, feature ? "atrium-feature-help" : "live-3d-help");
    const tissue = new THREE.MeshStandardMaterial({
      color: 0xc796a4, emissive: 0x372738, roughness: .57, transparent: true, depthWrite: false,
    });
    const original = new Set<THREE.Material>();
    atlas.traverse(node => {
      if (!(node instanceof THREE.Mesh)) return;
      for (const material of ([] as THREE.Material[]).concat(node.material)) original.add(material);
      node.material = tissue;
    });
    original.forEach(material => material.dispose());

    // Fit all case layers together, preserving their relative shapes and alignment.
    // The original meshes stay on the MRI grid for the linked slice.
    const overlays = meshes.map(mesh => mesh.clone());
    if (overlays.length) {
      const placement = new THREE.Group();
      placement.add(...overlays);
      // Convert the live slice-up axes to the showcase axes, then tilt toward the atlas cavity.
      placement.rotation.set(-Math.PI / 2, 0, -Math.PI / 3, "ZYX");
      const caseBounds = new THREE.Box3().setFromObject(placement, true);
      const ratio = cavity.getSize(new THREE.Vector3()).divide(caseBounds.getSize(new THREE.Vector3()));
      const scale = .91 * Math.min(ratio.x, ratio.y, ratio.z);
      placement.scale.setScalar(scale);
      placement.position.copy(cavityCentre).addScaledVector(caseBounds.getCenter(new THREE.Vector3()), -scale);
      atlas.add(placement);
    }

    const group = new THREE.Group();
    atlas.position.sub(centre);
    group.scale.setScalar(1 / extent);
    group.add(atlas);
    stage.scene.add(group);
    caption.textContent = overlays.length
      ? "Visible segmentation layers are fitted into the atlas for illustration."
      : "This case has no 3D segmentation surfaces to show inside the atlas.";
    if (opacity) {
      opacity.disabled = false;
      bindOpacity(opacity, tissue, stage.render, signal);
    } else {
      tissue.opacity = .15;
      stage.render();
    }
    return {
      reset: stage.reset,
      setRotation: stage.setRotation,
      syncLayers: () => {
        overlays.forEach((overlay, index) => { overlay.visible = meshes[index].visible; });
        stage.render();
      },
    };
  } catch {
    if (!signal.aborted) caption.textContent = "The whole-heart atlas could not be opened.";
  }
}

export async function mountFeatureHeart(figure: HTMLElement, predictionUrl: string, signal: AbortSignal, onLoss: () => void) {
  const buffer = await readBuffer(predictionUrl, signal);
  signal.throwIfAborted();
  const material = new THREE.MeshStandardMaterial({
    color: layers[0][2], roughness: .56, side: THREE.DoubleSide,
  });
  const prediction = new THREE.Mesh(surfaceGeometry(buffer), material);
  const guide = await showHeart(figure, null, [prediction], signal, { onLoss });
  if (!guide) {
    prediction.geometry.dispose();
    material.dispose();
    throw new Error("Featured heart could not be opened");
  }
  return guide.setRotation;
}

export async function mountLive3D(
  workspace: HTMLElement, status: HTMLElement, manifest: Manifest,
  slicer: HTMLInputElement, scan: HTMLImageElement, signal: AbortSignal,
): Promise<void> {
  const supplied = Object.entries(manifest.surfaces ?? {});
  const buffers = new Map(await Promise.all(supplied.map(async ([kind, surface]) =>
    [kind as SurfaceKind, "url" in surface ? await readBuffer(surface.url, signal) : null] as const,
  )));
  signal.throwIfAborted();
  const get = <T extends HTMLElement = HTMLElement>(selector: string) => workspace.querySelector<T>(selector)!;
  const { key, width, height, count, columns } = manifest;
  const caseTitle = key === "brain" ? "Brain and tumour" : "Left atrial cavity";
  const heart = get("[data-heart-guide]");
  heart.hidden = key !== "atrium";
  get("[data-3d-panes]").toggleAttribute("data-heart", !heart.hidden);
  get("[data-3d-case-title]").textContent = caseTitle;

  const stage = openStage(
    get("[data-case-stage]"), caseTitle + " with a linked MRI slice", new THREE.Vector3(.98, 1.23, 1.27),
    signal, () => {
      workspace.hidden = true;
      status.classList.remove("visually-hidden");
      status.textContent = "The 3D view lost its graphics connection. Reopen it or use the linked 2D slices.";
    },
  );
  const viewportLayers = get<HTMLFieldSetElement>("[data-3d-layers]");
  viewportLayers.querySelectorAll("label").forEach(label => label.remove());
  function layerToggle(name: string, checked: boolean, disabled = false, kind = "") {
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = checked;
    input.disabled = disabled;
    const label = document.createElement("label");
    if (kind) label.className = kind;
    label.append(input, name);
    viewportLayers.append(label);
    return input;
  }

  const startLayer = buffers.get("cps") ? "cps" : buffers.get("baseline") ? "baseline" : "reference";
  const displayed: { input: HTMLInputElement; mesh: SegmentationMesh }[] = [];
  for (const [kind, defaultLabel, color] of layers) {
    if (!buffers.has(kind)) continue;
    const data = buffers.get(kind);
    const label = manifest.panels.find(panel => panel.kind === kind)?.label ?? defaultLabel;
    const input = layerToggle(data ? label : label + " (empty)", !!data && kind === startLayer, !data, kind);
    if (!data) continue;
    const material = new THREE.MeshStandardMaterial({ color, roughness: .48, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(surfaceGeometry(data), material);
    stage.scene.add(mesh);
    displayed.push({ input, mesh });
  }

  const support = buffers.get("brain");
  const opacityField = get("[data-anatomy-opacity]");
  const opacity = get<HTMLInputElement>("[data-anatomy-opacity] input");
  opacityField.hidden = key === "brain" && !support;
  opacity.disabled = key === "atrium";
  get("[data-anatomy-opacity-label]").textContent = key === "brain" ? "Brain opacity" : "Heart opacity";
  if (support) {
    const material = new THREE.MeshStandardMaterial({
      color: 0x9bb8c7, transparent: true, depthWrite: false, roughness: .75,
    });
    const mesh = new THREE.Mesh(surfaceGeometry(support), material);
    stage.scene.add(mesh);
    bindOpacity(opacity, material, stage.render, signal);
  }

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("MRI slice canvas unavailable");
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  signal.addEventListener("abort", () => texture.dispose(), { once: true });
  const unit = 1 / Math.max(count, width, height);
  const plane = new THREE.Mesh(
    new THREE.PlaneGeometry(width * unit, height * unit),
    new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide, transparent: true, opacity: .76, depthWrite: false }),
  );
  plane.rotation.x = Math.PI / 2;
  stage.scene.add(plane);
  const showSlice = layerToggle("MRI slice", true);
  const sliceCaption = get("[data-3d-slice]");
  let heartView: Awaited<ReturnType<typeof showHeart>>;
  function drawSlice() {
    const index = Number(slicer.value);
    const x = (index % columns) * width;
    const y = Math.floor(index / columns) * height;
    context!.drawImage(scan, x, y, width, height, 0, 0, width, height);
    texture.needsUpdate = true;
    plane.position.y = (index - (count - 1) / 2) * unit;
    sliceCaption.textContent = "Linked slice " + (index + 1) + " / " + count;
    stage.render();
  }
  function syncLayers() {
    const multiple = displayed.filter(({ input }) => input.checked).length > 1;
    for (const { input, mesh } of displayed) {
      mesh.visible = input.checked;
      mesh.material.transparent = multiple;
      mesh.material.opacity = multiple ? .60 : 1;
      mesh.material.depthWrite = !multiple;
    }
    plane.visible = showSlice.checked;
    stage.render();
    heartView?.syncLayers();
  }
  viewportLayers.addEventListener("change", syncLayers, { signal });
  slicer.addEventListener("input", drawSlice, { signal });
  get("[data-reset-3d]").addEventListener("click", () => {
    stage.reset();
    heartView?.reset();
  }, { signal });
  workspace.hidden = false;
  const simplified = supplied.some(([, surface]) => "simplified" in surface && surface.simplified);
  const notice = simplified ? "Some 3D surfaces use reduced display detail." : key === "brain" && !support
    ? "A brain outline could not be derived from this upload." : "";
  status.textContent = notice || "3D view ready.";
  status.classList.toggle("visually-hidden", !notice);
  drawSlice();
  syncLayers();
  if (key === "atrium") {
    heartView = await showHeart(heart, opacity, displayed.map(({ mesh }) => mesh), signal);
    heartView?.syncLayers();
  }
}
