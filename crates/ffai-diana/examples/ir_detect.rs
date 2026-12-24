//! Instrument A of the Ir campaign: ONE serial `detect`, framed for callgrind.
//!
//! ```sh
//! # under WSL — see tools/diana_ir.sh, which sets the environment this needs
//! valgrind --tool=callgrind --collect-atstart=no --toggle-collect='*ir_region_detect*' \
//!     target/release/examples/ir_detect corpora/cache/coco-val2017/000000000785.jpg n
//! ```
//!
//! The warm-up call runs OUTSIDE the toggled region, so the count covers one
//! steady-state image and not the lazy weight load. The region runs inside
//! `serial_scope`, so no pool is installed and every kernel takes its serial
//! arm — callgrind then sees one thread doing all the work, which is what makes
//! the count exact run to run.
//!
//! Work-parity anchors are printed beside the count: a change that moves any of
//! them changed the experiment, not the code (`instruction-counting` §3).
//!
//! A fourth argument picks another public operation of the same crate, each
//! with a region of its own name:
//!
//! | arguments | region | what it counts |
//! |---|---|---|
//! | `<image> n rect` | `ir_region_detect` | one `DetectEngine::detect` |
//! | `<image> n rect depth` | `ir_region_depth` | one `DepthEngine::depth`, raw stride-4 map |
//! | `<image> n rect depth-full` | `ir_region_depth` | the same with `full_resolution` |
//! | `<frame dir> n rect live <frames>` | `ir_region_live` | a `LiveSession` over a clip, change gate on |

use std::path::Path;
use std::sync::Arc;

use ffai_core::engine::{DepthEngine, DepthOptions, DepthOutput, DetectEngine, DetectOptions};
use ffai_core::types::{DetectOutput, ImageBuffer};
use ffai_diana::live::{LiveConfig, LiveSession, LiveStats};
use ffai_diana::{depth_engine::Yolo26Depth, engine::Yolo26, image::Geometry};

/// The toggled region. `inline(never)` so the symbol exists for callgrind.
#[inline(never)]
pub fn ir_region_detect(engine: &Yolo26, image: &ImageBuffer, opts: &DetectOptions) -> DetectOutput {
    ffai_diana::parallel::serial_scope(|| engine.detect(image, opts)).expect("detect")
}

/// The depth region: one image through the depth engine.
#[inline(never)]
pub fn ir_region_depth(engine: &Yolo26Depth, image: &ImageBuffer, opts: &DepthOptions) -> DepthOutput {
    ffai_diana::parallel::serial_scope(|| engine.depth(image, opts)).expect("depth")
}

/// The live region: a fresh session over a whole clip. The change gate
/// decides which frames reach the detector, as it does for a camera.
#[inline(never)]
pub fn ir_region_live(engine: &Arc<Yolo26>, frames: &[ImageBuffer]) -> (Vec<DetectOutput>, LiveStats) {
    let mut session = LiveSession::new(Arc::clone(engine), LiveConfig::default(), DetectOptions::default());
    let outs = ffai_diana::parallel::serial_scope(|| {
        frames.iter().map(|f| session.process(f).expect("live")).collect()
    });
    (outs, session.stats().clone())
}

fn hash_detections(h: &mut u64, out: &DetectOutput) {
    for d in &out.detections {
        for v in [d.x0, d.y0, d.x1, d.y1, d.confidence] {
            fnv(h, &v.to_bits().to_le_bytes());
        }
        fnv(h, &d.class_id.to_le_bytes());
    }
}

fn run_depth(path: &str, tier: &str, geometry: Geometry, full_resolution: bool) -> Result<(), Box<dyn std::error::Error>> {
    let image = ffai_media::load_image(Path::new(path))?;
    let engine = Yolo26Depth::build(tier, geometry, "models");
    let opts = DepthOptions { full_resolution };
    let warm = ffai_diana::parallel::serial_scope(|| engine.depth(&image, &opts))?;
    let out = ir_region_depth(&engine, &image, &opts);

    // Bits, not values: the full-resolution map marks unmapped pixels NaN,
    // which never equals itself.
    let bits = |o: &DepthOutput| {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in &o.depth {
            fnv(&mut h, &v.to_bits().to_le_bytes());
        }
        h
    };
    let h = bits(&out);
    let finite = out.depth.iter().filter(|v| v.is_finite()).count();
    println!(
        "anchors depth tier={tier} geom={geometry:?} img={}x{} full={full_resolution} map={}x{} finite={finite} fnv={h:016x} warm_eq={}",
        image.width,
        image.height,
        out.width,
        out.height,
        bits(&warm) == h
    );
    Ok(())
}

fn run_live(dir: &str, tier: &str, geometry: Geometry, count: usize) -> Result<(), Box<dyn std::error::Error>> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "png" || x == "jpg"))
        .collect();
    paths.sort();
    paths.truncate(count);
    if paths.len() != count {
        return Err(format!("{dir} holds {} frames, {count} wanted", paths.len()).into());
    }
    let frames = paths.iter().map(|p| ffai_media::load_image(p)).collect::<Result<Vec<_>, _>>()?;

    let engine = Arc::new(Yolo26::build(tier, geometry, "models"));
    let warm = ffai_diana::parallel::serial_scope(|| engine.detect(&frames[0], &DetectOptions::default()))?;
    let (outs, st) = ir_region_live(&engine, &frames);

    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for o in &outs {
        hash_detections(&mut h, o);
    }
    let dets: usize = outs.iter().map(|o| o.detections.len()).sum();
    println!(
        "anchors live tier={tier} geom={geometry:?} img={}x{} frames={} processed={} gated={} forced={} dets={dets} fnv={h:016x} warm_eq={}",
        frames[0].width,
        frames[0].height,
        st.frames,
        st.processed,
        st.gated,
        st.forced,
        warm.detections == outs[0].detections
    );
    Ok(())
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: ir_detect <image> [tier] [rect|square] [depth|depth-full|live <frames>]")?;
    let tier = args.next().unwrap_or_else(|| "n".into());
    let geometry = if args.next().as_deref() == Some("square") { Geometry::Square } else { Geometry::Rect };
    match args.next().as_deref() {
        None | Some("detect") => {}
        Some("depth") => return run_depth(&path, &tier, geometry, false),
        Some("depth-full") => return run_depth(&path, &tier, geometry, true),
        Some("live") => {
            let count = args.next().ok_or("live needs a frame count")?.parse()?;
            return run_live(&path, &tier, geometry, count);
        }
        Some(other) => return Err(format!("unknown operation `{other}`").into()),
    }

    let image = ffai_media::load_image(Path::new(&path))?;
    let engine = Yolo26::build(&tier, geometry, "models");
    let opts = DetectOptions::default();

    // Warm-up: loads the weights and fills every lazy cache. Not counted.
    let warm = ffai_diana::parallel::serial_scope(|| engine.detect(&image, &opts))?;
    std::hint::black_box(&warm);
    // Drain the deterministic counters so the region's reading is its own.
    let _ = ffai_diana::conv3x3::take_macs();
    let _ = ffai_diana::conv3x3::take_im2col_elems();
    let _ = ffai_diana::conv3x3::take_acts();
    let _ = ffai_diana::silu::take_silu_split();

    let out = ir_region_detect(&engine, &image, &opts);
    std::hint::black_box(&out);

    let macs = ffai_diana::conv3x3::take_macs();
    let im2col = ffai_diana::conv3x3::take_im2col_elems();
    let acts = ffai_diana::conv3x3::take_acts();
    let (s_el, s_calls, p_el, p_calls) = ffai_diana::silu::take_silu_split();

    let mut h = 0xcbf2_9ce4_8422_2325u64;
    hash_detections(&mut h, &out);
    println!(
        "anchors tier={tier} geom={geometry:?} img={}x{} dets={} fnv={h:016x} macs={macs} im2col_elems={im2col} acts={acts} silu_serial={s_el}/{s_calls} silu_par={p_el}/{p_calls} warm_eq={}",
        image.width,
        image.height,
        out.detections.len(),
        warm.detections == out.detections
    );
    Ok(())
}
