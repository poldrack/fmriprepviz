"use strict";
globalThis.createFmriprepViewer = function(bundle, limit) {
    const math = globalThis.FmriprepSlice;
    const root = document.getElementById("slice-viewer");
    const status = document.getElementById("slice-status");
    const coordinates = document.getElementById("slice-coordinates");
    const shape = bundle.grid.shape, affine = bundle.grid.affine;
    const fields = ["a", "b", "difference"];
    const names = ["Sagittal · P left / A right", "Coronal · L left / R right", "Axial · L left / R right"];
    let position = null, pair = null, active = null, masks = null;
    let cache = new Map(), generation = 0, controller = null, blinkTimer = null, phase = 0;
    const canvases = [], sliders = [];
    const supported = typeof DecompressionStream !== "undefined";

    async function decode(encoded, dtype, signal) {
        const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
        const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"), {signal});
        const buffer = await new Response(stream).arrayBuffer();
        if (signal && signal.aborted) throw new DOMException("Cancelled", "AbortError");
        const count = shape.reduce((a,b) => a*b, 1);
        if (buffer.byteLength !== count * (dtype === "float" ? 4 : 1)) throw Error("Unexpected volume size");
        if (dtype !== "float") return new Uint8Array(buffer);
        const values = new Float32Array(count), source = new DataView(buffer);
        for (let i=0; i<count; i++) values[i] = source.getFloat32(i*4, true);
        return values;
    }
    const masksPromise = supported ? Promise.all(
        ["pial", "white", "comparison"].map(async key => [key, await decode(bundle.masks[key], "mask")])
    ).then(entries => Object.fromEntries(entries)) : null;
    // Register a rejection handler immediately; selectPair will display any error.
    if (masksPromise) masksPromise.catch(() => {});

    function stopBlink() {
        if (blinkTimer !== null) clearInterval(blinkTimer);
        blinkTimer = null; phase = 0;
        document.getElementById("slice-blink").textContent = "Blink current A/B";
    }
    function reset() {
        if (!pair) return;
        position = math.toVoxel([pair.cuts.x[0], pair.cuts.y[0], pair.cuts.z[0]], affine, shape);
        render();
    }
    async function selectPair(selected) {
        const ticket = ++generation;
        pair = selected; stopBlink(); active = null; root.hidden = true;
        if (controller) controller.abort();
        if (!supported) {
            root.setAttribute("aria-busy", "false");
            status.textContent = "Interactive decoding is unavailable. Use a current Chrome, Firefox, Edge or Safari browser; the static overview remains available below.";
            return;
        }
        controller = new AbortController();
        const signal = controller.signal;
        const ids = [String(pair.left), String(pair.right)];
        for (const key of cache.keys()) if (!ids.includes(key)) cache.delete(key);
        status.textContent = "Loading selected pair…";
        root.setAttribute("aria-busy", "true");
        try {
            masks = await masksPromise;
            if (ticket !== generation) return;
            const arrays = await Promise.all(ids.map(id => cache.get(id) || decode(bundle.volumes[id], "float", signal)));
            if (ticket !== generation) return;
            cache = new Map(ids.map((id,i) => [id, arrays[i]]));
            active = {a: arrays[0], b: arrays[1]};
            if (position === null) reset(); else render();
            root.hidden = false;
            status.textContent = "Click a panel to move linked crosshairs. Scroll or use arrow keys over a panel to step its slice.";
        } catch (error) {
            if (ticket === generation && error.name !== "AbortError") {
                status.textContent = `Cannot decode this pair: ${error.message}. The static overview remains available below.`;
            }
        } finally {
            if (ticket === generation) root.setAttribute("aria-busy", "false");
        }
    }
    function color(value, difference) {
        if (!Number.isFinite(value)) return [0,0,0];
        if (!difference) {
            const gray = Math.round(math.clamp((value+2)/4,0,1)*255);
            return [gray,gray,gray];
        }
        const t = math.clamp((value+limit)/(2*limit),0,1);
        const palette = bundle.difference_palette;
        return palette[Math.round(t*(palette.length-1))];
    }
    function boundary(mask, plane, x, y, nx, ny) {
        const voxel = math.pixelToVoxel(plane,x,y,position,shape);
        const here = mask[math.index(voxel,shape)];
        if (!here) return false;
        return [[-1,0],[1,0],[0,-1],[0,1]].some(([dx,dy]) => {
            if (x+dx<0 || x+dx>=nx || y+dy<0 || y+dy>=ny) return true;
            return !mask[math.index(math.pixelToVoxel(plane,x+dx,y+dy,position,shape),shape)];
        });
    }
    function slicePixels(plane, field, nx, ny) {
        const pixels = new ImageData(nx,ny), difference = field === "difference";
        const mask = difference ? masks.comparison : masks.pial;
        const shown = blinkTimer !== null && field === "a" ? (phase%2 ? "b" : "a") : field;
        for (let y=0; y<ny; y++) for (let x=0; x<nx; x++) {
            const i = math.index(math.pixelToVoxel(plane,x,y,position,shape),shape);
            const value = difference ? active.b[i]-active.a[i] : active[shown][i];
            let rgb = mask[i] ? color(value,difference) : [0,0,0];
            if (boundary(masks.white,plane,x,y,nx,ny) || boundary(masks.pial,plane,x,y,nx,ny)) {
                rgb = difference ? [136,136,136] : [255,50,50];
            }
            pixels.data.set([...rgb,255],4*(x+nx*y));
        }
        return pixels;
    }
    function drawCanvas(canvas) {
        const plane = Number(canvas.dataset.plane), field = canvas.dataset.field;
        const [h,v] = math.axes(plane), nx=shape[h], ny=shape[v];
        const raw = document.createElement("canvas"); raw.width=nx; raw.height=ny;
        raw.getContext("2d").putImageData(slicePixels(plane,field,nx,ny),0,0);
        canvas.width = Math.max(1,Math.round(nx*affine[h][h]*2));
        canvas.height = Math.max(1,Math.round(ny*affine[v][v]*2));
        const ctx=canvas.getContext("2d"); ctx.imageSmoothingEnabled=false;
        ctx.drawImage(raw,0,0,canvas.width,canvas.height);
        const [x,y]=math.voxelToPixel(plane,position,shape);
        ctx.strokeStyle="#44eeaa"; ctx.lineWidth=1;
        ctx.beginPath(); ctx.moveTo(x/nx*canvas.width,0);ctx.lineTo(x/nx*canvas.width,canvas.height);
        ctx.moveTo(0,y/ny*canvas.height);ctx.lineTo(canvas.width,y/ny*canvas.height);ctx.stroke();
        canvas.dataset.voxel = position.join(",");
    }
    function render() {
        if (!active || !position) return;
        const world=math.toWorld(position,affine);
        coordinates.textContent = `RAS coordinates (mm): x=${world[0].toFixed(2)}, y=${world[1].toFixed(2)}, z=${world[2].toFixed(2)}`;
        sliders.forEach((slider,i) => {slider.value=position[i]; slider.nextElementSibling.textContent=`${"xyz"[i]}=${world[i].toFixed(2)} mm`;});
        canvases.forEach(drawCanvas);
        document.getElementById("slice-a-label").textContent = blinkTimer !== null ? `Blink: ${phase%2 ? "B" : "A"}` : "Image A";
    }
    function step(plane, amount) {
        if (!position || !active) return;
        position[plane]=math.clamp(position[plane]+amount,0,shape[plane]-1);
        render();
    }
    function wireCanvas(canvas, plane) {
        canvas.addEventListener("click", event => {
            if (!active) return;
            const bounds=canvas.getBoundingClientRect(), [h,v]=math.axes(plane);
            position=math.pixelToVoxel(plane,(event.clientX-bounds.left)/bounds.width*shape[h],
                                      (event.clientY-bounds.top)/bounds.height*shape[v],position,shape);
            canvas.focus(); render();
        });
        canvas.addEventListener("wheel", event => {event.preventDefault();step(plane,event.deltaY>0 ? -1:1);},{passive:false});
        canvas.addEventListener("keydown", event => {
            if (["ArrowUp","ArrowRight","ArrowDown","ArrowLeft"].includes(event.key)) {
                event.preventDefault();step(plane,["ArrowUp","ArrowRight"].includes(event.key)?1:-1);
            }
        });
    }
    function buildControls() {
        const controls=document.getElementById("slice-sliders");
        for(let plane=0;plane<3;plane++) {
            const label=document.createElement("label");label.textContent=names[plane];
            const slider=document.createElement("input");slider.type="range";slider.min=0;slider.max=shape[plane]-1;
            slider.id=`slice-${"xyz"[plane]}`;slider.setAttribute("aria-label",`${names[plane]} slice`);
            slider.addEventListener("input",()=>{if(position){position[plane]=Number(slider.value);render();}});
            const value=document.createElement("span");label.append(slider,value);controls.append(label);sliders.push(slider);
        }
    }
    function buildPanels() {
        for(const field of fields) {
            const title=document.createElement("h3");title.textContent={a:"Image A",b:"Image B",difference:"B − A"}[field];
            if(field==="a")title.id="slice-a-label";root.append(title);
            const row=document.createElement("div");row.className="slice-row";
            for(let plane=0;plane<3;plane++) {
                const figure=document.createElement("figure"),caption=document.createElement("figcaption");
                caption.textContent=names[plane];
                const canvas=document.createElement("canvas");canvas.dataset.field=field;canvas.dataset.plane=plane;canvas.tabIndex=0;
                canvas.setAttribute("aria-label",`${title.textContent} ${names[plane]}`);
                wireCanvas(canvas,plane);canvases.push(canvas);figure.append(caption,canvas);row.append(figure);
            }
            root.append(row);
        }
    }
    buildControls();buildPanels();
    document.getElementById("reset-slices").addEventListener("click",reset);
    document.getElementById("slice-blink").addEventListener("click",()=>{
        if(blinkTimer!==null){stopBlink();render();return;}
        if(!active)return;
        phase=0;blinkTimer=setInterval(()=>{phase++;render();},600);
        document.getElementById("slice-blink").textContent="Stop blinking";render();
    });
    document.addEventListener("visibilitychange",()=>{if(document.hidden){stopBlink();render();}});
    return {selectPair, reset};
};
