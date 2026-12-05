//! End-to-end checks that nb-lib evaluates through the Nickel pipeline into
//! the simulator's scene type.

use nb_nickel::{read_params, Override};
use nb_sim::integrations::nickel::{link_blocking, scene_from_linked};
use nb_sim::serialize::CurrentShape;

/// nb-lib lives in its own repository. Use `NB_LIB_DIR`, else the sibling
/// checkout `../nb-lib`.
fn lib_dir() -> String {
    if let Ok(dir) = std::env::var("NB_LIB_DIR") {
        return dir;
    }
    let sibling = format!("{}/../nb-lib", env!("CARGO_MANIFEST_DIR"));
    assert!(
        std::path::Path::new(&sibling).join("scene.ncl").exists(),
        "nb-lib not found at {sibling}; check out https://github.com/neuronbench/nb-lib next to nb-sim or set NB_LIB_DIR"
    );
    sibling
}

fn lib(path: &str) -> String {
    format!("{}/{path}", lib_dir())
}

fn on_current(scene: &nb_sim::serialize::Scene, neuron: usize, stim: usize) -> f32 {
    match &scene.neurons[neuron].stimulator_segments[stim].stimulator.current_shape {
        CurrentShape::SquareWave { on_current_uamps_per_square_cm, .. } => *on_current_uamps_per_square_cm,
        other => panic!("expected a square wave, got {other:?}"),
    }
}

#[test]
fn scene_evaluates_to_two_connected_cells() {
    let linked = link_blocking(&lib("scene.ncl")).unwrap();
    let scene = scene_from_linked(&linked, &[]).unwrap();
    assert_eq!(scene.neurons.len(), 2);
    assert_eq!(scene.neurons[0].neuron.segments.len(), 448);
    assert_eq!(scene.neurons[0].neuron.membranes.len(), 5);
    assert_eq!(scene.synapses.len(), 2);
    assert_eq!(scene.neurons[0].stimulator_segments[0].segment, 100);
    assert_eq!(on_current(&scene, 0, 0), 10.0);
    assert_eq!(scene.neurons[0].location.x_mm, 0.5);
    let soma = &scene.neurons[0].neuron.membranes[0];
    assert_eq!(soma.membrane_channels.len(), 3);
    assert_eq!(scene.synapses[0].synapse_membranes.presynaptic_pumps[0].transmitter, "Glutamate");
}

#[test]
fn scene_params_are_sliders_and_override_the_scene() {
    let linked = link_blocking(&lib("scene.ncl")).unwrap();
    let specs = read_params(&linked).unwrap();
    let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["stim_current", "stim_offset_sec", "spacing_mm"], "declaration order is preserved");
    let stim = specs.iter().find(|s| s.name == "stim_current").unwrap();
    assert_eq!((stim.default, stim.min), (10.0, Some(0.0)));
    let max = stim.max.expect("stim_current declares an nb.Slider range");
    assert!(max > stim.default);
    assert!(stim.doc.as_deref().unwrap().contains("current"));

    let scene = scene_from_linked(&linked, &[Override::number("params.stim_current", 25.0)]).unwrap();
    assert_eq!(on_current(&scene, 0, 0), 25.0);

    let err = scene_from_linked(&linked, &[Override::number("params.stim_current", max + 1.0)]).unwrap_err();
    assert!(err[0].message.contains("slider range"), "{}", err[0].render());
}

#[test]
fn refractory_demo_builds_a_row_of_neurons() {
    let linked = link_blocking(&lib("demos/refractory.ncl")).unwrap();
    let scene = scene_from_linked(&linked, &[]).unwrap();
    assert_eq!(scene.neurons.len(), 11);
    assert_eq!(scene.neurons[0].neuron.segments.len(), 14);
    assert_eq!(scene.neurons[3].stimulator_segments.len(), 2);
    let scene = scene_from_linked(&linked, &[Override::number("params.columns", 4.0)]).unwrap();
    assert_eq!(scene.neurons.len(), 4);
}

#[test]
fn onnx_clamp_demo_binds_a_model_to_the_soma() {
    use nb_sim::serialize::{ModelInput, ModelOutput};

    let linked = link_blocking(&lib("demos/onnx_clamp.ncl")).unwrap();
    let scene = scene_from_linked(&linked, &[Override::number("params.target_mv", -30.0)]).unwrap();
    assert_eq!(scene.neurons.len(), 2);
    let [model] = scene.models.as_slice() else { panic!("expected one model, got {:?}", scene.models) };
    assert_eq!(model.url, "../models/voltage_clamp.onnx");
    assert!(matches!(&model.inputs[1], ModelInput::Constant { values } if values == &vec![-30.0]));
    let ModelOutput::InjectCurrent { taps, .. } = &model.outputs[0] else { panic!("expected InjectCurrent") };
    assert_eq!((taps[0].neuron, taps[0].segment), (0, 1));

    // The model the demo names exists and binds to the demo's inputs/outputs.
    let path = nb_nickel::resolve_path(&lib("demos/onnx_clamp.ncl"), &model.url);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let program = nb_sim::onnx::Program::from_bytes(&bytes, Default::default()).unwrap();
    nb_sim::onnx::coupling::ModelInstance::bind(std::sync::Arc::new(program), model.clone()).unwrap();

    // Scenes without `models` still decode.
    let scene = scene_from_linked(&link_blocking(&lib("scene.ncl")).unwrap(), &[]).unwrap();
    assert!(scene.models.is_empty());
}

#[test]
fn errors_point_at_the_library_file_and_line() {
    let tmp = format!("{}/target/nickel-test-lib", env!("CARGO_MANIFEST_DIR"));
    let _ = std::fs::remove_dir_all(&tmp);
    for f in ["scene.ncl", "synapse.ncl", "membranes.ncl", "default_swc_neuron.ncl", "neurons/neuron_3.ncl"] {
        let dst = format!("{tmp}/{f}");
        std::fs::create_dir_all(std::path::Path::new(&dst).parent().unwrap()).unwrap();
        std::fs::copy(lib(f), dst).unwrap();
    }
    let channels = std::fs::read_to_string(lib("channels.ncl")).unwrap();
    // Nickel is lazy: a contract on a library entry the scene never uses is
    // never checked, so break a channel that the scene's membranes do use.
    let bad_line = channels.lines().position(|l| l.contains("sigma = 0.030")).unwrap() + 1;
    std::fs::write(format!("{tmp}/channels.ncl"), channels.replacen("sigma = 0.030", "sigmaa = 0.030", 1)).unwrap();

    let linked = link_blocking(&format!("{tmp}/scene.ncl")).unwrap();
    let err = scene_from_linked(&linked, &[]).unwrap_err();
    let rendered = err[0].render();
    assert!(rendered.contains("sigmaa"), "{rendered}");
    let (file, line, _) = err[0].primary_location().unwrap();
    assert!(file.ends_with("channels.ncl"), "{rendered}");
    assert!(line > 0 && line <= bad_line, "{rendered}");
}

#[test]
fn schema_file_is_current() {
    let embedded = nb_nickel::PRELUDE_SCHEMA;
    let generated = nb_sim::nickel_schema::generate();
    assert!(
        embedded == generated,
        "nb-nickel's prelude/schema.ncl is stale; run `cargo run --bin gen_nickel_schema` and commit it in nb-nickel"
    );
}

/// The digit models read only constants; every segment exists.
struct NoSim;
impl nb_sim::onnx::coupling::SimState for NoSim {
    fn voltage_mv(&self, _: nb_sim::serialize::SegmentRef) -> Option<f32> { Some(-70.0) }
    fn time_sec(&self) -> f32 { 0.0 }
    fn channel_count(&self, _: nb_sim::serialize::SegmentRef) -> Option<usize> { None }
    fn has_synapse(&self, _: u32) -> bool { false }
}

/// Evaluate a digit demo with `params.sample` set, run its model once, and
/// return the neuron given the most current, that current, and the trace.
fn run_digit_demo(path: &str, sample: usize) -> (usize, f32, Vec<nb_sim::onnx::Activation>) {
    use nb_sim::onnx::coupling::{ModelInstance, Step};

    let linked = link_blocking(path).unwrap();
    let scene = scene_from_linked(&linked, &[Override::number("params.sample", sample as f64)]).unwrap();
    assert_eq!(scene.neurons.len(), 10);
    let model = &scene.models[0];
    let bytes = std::fs::read(nb_nickel::resolve_path(path, &model.url)).unwrap();
    let program = nb_sim::onnx::Program::from_bytes(&bytes, Default::default()).unwrap();
    let mut instance = ModelInstance::bind(std::sync::Arc::new(program), model.clone()).unwrap();
    let (Step::Ran(effects), trace) = instance.step_traced(&NoSim).unwrap() else { panic!("not ready") };
    let (winner, current) = effects
        .currents
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(seg, i)| (seg.neuron as usize, *i))
        .unwrap();
    (winner, current, trace)
}

#[test]
fn onnx_digits_demo_fires_the_neuron_for_each_sample_digit() {
    for sample in 0..20 {
        let (winner, current, trace) = run_digit_demo(&lib("demos/onnx_digits.ncl"), sample);
        assert_eq!(winner, sample / 2, "sample {sample}");
        assert!(current > 50.0, "sample {sample}: winner gets only {current}");
        let image = trace.iter().find(|a| a.name == "reshape1").expect("the image layer");
        assert_eq!(image.tensor.shape, vec![8, 8]);
    }
}

#[test]
fn onnx_mnist_demo_runs_the_zoo_cnn_on_ascii_digits() {
    let path = lib("demos/onnx_mnist.ncl");
    // Sample 10, a 5, reads as a 6 once its pixels are rounded to 4 levels;
    // models/mnist_samples.ncl records that as its `predicted`.
    let mut correct = 0;
    for sample in 0..20 {
        let (winner, current, _) = run_digit_demo(&path, sample);
        let expected = if sample == 10 { 6 } else { sample / 2 };
        assert_eq!(winner, expected, "sample {sample}");
        assert!(current > 50.0, "sample {sample}: winner gets only {current}");
        correct += usize::from(winner == sample / 2);
    }
    assert_eq!(correct, 19);

    // Sample 20 is the hand-drawn 2 in the demo file.
    let (winner, _, trace) = run_digit_demo(&path, 20);
    assert_eq!(winner, 2);
    let shapes: Vec<_> = trace.iter().map(|a| (a.op, a.tensor.shape.clone())).collect();
    assert!(shapes.contains(&("Conv2d", vec![1, 16, 14, 14])), "{shapes:?}");
    assert!(shapes.contains(&("MaxPool2d", vec![1, 16, 4, 4])), "{shapes:?}");
}

/// Voltages read from a map; segments not in it don't exist.
struct MapSim(std::collections::HashMap<nb_sim::serialize::SegmentRef, f32>);

impl nb_sim::onnx::coupling::SimState for MapSim {
    fn voltage_mv(&self, segment: nb_sim::serialize::SegmentRef) -> Option<f32> {
        self.0.get(&segment).copied()
    }
    fn time_sec(&self) -> f32 {
        0.0
    }
    fn channel_count(&self, segment: nb_sim::serialize::SegmentRef) -> Option<usize> {
        self.0.get(&segment).map(|_| 3)
    }
    fn has_synapse(&self, _: u32) -> bool {
        false
    }
}

#[test]
fn onnx_mnist_neurons_demo_reads_the_painted_retina_and_drives_allen_cells() {
    use nb_sim::onnx::coupling::{ModelInstance, Step};
    use nb_sim::serialize::SegmentRef;

    let path = lib("demos/onnx_mnist_neurons.ncl");
    let linked = link_blocking(&path).unwrap();
    let scene = scene_from_linked(&linked, &[Override::number("params.sample", 6.0)]).unwrap();
    // 784 pixel cells, 4 hidden and 10 digit cells, the Allen ones decimated
    // to about a tenth of the original's 1497 points.
    assert_eq!(scene.neurons.len(), 784 + 14);
    let allen = &scene.neurons[784].neuron;
    assert!((100..200).contains(&allen.segments.len()), "{}", allen.segments.len());

    // The canvas starts as the sample image: a 3 reaching well down the grid.
    let canvas = &scene.canvases[0];
    assert_eq!((canvas.width, canvas.height, canvas.taps.len(), canvas.initial.len()), (28, 28, 784, 784));
    let rows: Vec<usize> = (0..28).filter(|r| canvas.initial[r * 28..(r + 1) * 28].iter().any(|v| *v > 0.0)).collect();
    assert!(rows.len() > 12 && *rows.last().unwrap() > 18, "painted rows {rows:?}");

    // Pixel cells sit at rest (the black level the model's input expects)
    // plus their painted depolarization (1 mV per µA/cm² on the pixel
    // membrane); every other segment rests.
    let nb_sim::serialize::ModelInput::Voltages { offset_mv: rest, .. } = scene.models[0].inputs[0] else {
        panic!("the model reads the retina's voltages")
    };
    let mut volts = std::collections::HashMap::new();
    for n in 784..scene.neurons.len() {
        for s in &scene.neurons[n].neuron.segments {
            volts.insert(SegmentRef { neuron: n as u32, segment: s.id as u32 }, rest);
        }
    }
    for (tap, v) in canvas.taps.iter().zip(&canvas.initial) {
        volts.insert(*tap, rest + v * canvas.max_uamps_per_square_cm);
    }

    let model = &scene.models[0];
    let bytes = std::fs::read(nb_nickel::resolve_path(&path, &model.url)).unwrap();
    let program = nb_sim::onnx::Program::from_bytes(&bytes, Default::default()).unwrap();
    let mut instance = ModelInstance::bind(std::sync::Arc::new(program), model.clone()).unwrap();
    let (Step::Ran(effects), _) = instance.step_traced(&MapSim(volts)).unwrap() else { panic!("not ready") };

    let soma = |n: u32| effects.currents.iter().find(|(t, _)| *t == SegmentRef { neuron: n, segment: 1 }).map_or(0.0, |c| c.1);
    let winner = (0..10).max_by(|a, b| soma(788 + a).total_cmp(&soma(788 + b))).unwrap();
    assert_eq!(winner, 3);
    assert!(soma(788 + 3) > 100.0);
    // Each hidden cell gets current on its dendrite tips, not its soma.
    for h in 0..4u32 {
        let on_tips: Vec<_> = effects.currents.iter().filter(|(t, _)| t.neuron == 784 + h).collect();
        assert!(!on_tips.is_empty() && on_tips.iter().all(|(t, _)| t.segment != 1), "hidden cell {h}: {on_tips:?}");
    }
    assert!(effects.currents.iter().filter(|(t, _)| (784..788).contains(&t.neuron)).any(|(_, c)| *c > 0.0));
}

#[test]
fn retina_cnn_demo_wires_cones_horizontal_cells_and_bipolars_to_two_cnns() {
    use nb_sim::serialize::{ModelInput, SegmentRef};

    let scene = scene_from_linked(&link_blocking(&lib("demos/retina_cnn.ncl")).unwrap(), &[]).unwrap();
    // Cones, horizontal cells, ON bipolars, ON ganglion cells, two digit rows.
    assert_eq!(scene.neurons.len(), 784 + 196 + 784 + 196 + 20);
    // Synapses index each one-segment neuron's list, so segment 0.
    assert!(scene.synapses.iter().all(|s| s.pre_segment == 0 && s.post_segment == 0));
    // Each horizontal cell pools up to 5x5 cones and feeds back onto them.
    let to_hc = scene.synapses.iter().filter(|s| (784..980).contains(&s.post_neuron)).count();
    let from_hc = scene.synapses.iter().filter(|s| (784..980).contains(&s.pre_neuron)).count();
    assert_eq!(to_hc, from_hc);
    assert!((196 * 9..=196 * 25).contains(&to_hc), "{to_hc}");
    // The cone -> ON bipolar receptor opens as glutamate falls.
    let cone_to_bipolar = scene.synapses.iter().find(|s| s.post_neuron == 980).unwrap();
    assert_eq!(cone_to_bipolar.pre_neuron, 0);
    assert!(cone_to_bipolar.synapse_membranes.postsynaptic_receptors[0].neurotransmitter_sensitivity.slope < 0.0);

    // One CNN reads the cones, the other the bipolars; light hyperpolarizes
    // cones, so the cone reading is scaled by a negative factor.
    let reads = |m: usize| match &scene.models[m].inputs[0] {
        ModelInput::Voltages { taps, scale, .. } => (taps[0], *scale),
        other => panic!("{other:?}"),
    };
    let (cone_tap, cone_scale) = reads(0);
    let (bipolar_tap, bipolar_scale) = reads(1);
    assert_eq!(cone_tap, SegmentRef { neuron: 0, segment: 1 });
    assert_eq!(bipolar_tap, SegmentRef { neuron: 980, segment: 1 });
    assert!(cone_scale < 0.0 && bipolar_scale > 0.0);
    assert!(scene.canvases[0].max_uamps_per_square_cm < 0.0);
    // The lighting is live on the canvas, not a parameter that reloads.
    let knobs = &scene.canvases[0].knobs;
    assert!(knobs.gain.is_some() && knobs.offset.is_some() && knobs.tilt.is_some());
    let params = read_params(&link_blocking(&lib("demos/retina_cnn.ncl")).unwrap()).unwrap();
    assert!(params.iter().all(|p| !["brightness", "background", "gradient"].contains(&p.name.as_str())));
}

#[test]
fn seizure_control_demo_stimulates_on_a_storm_only_while_the_controller_is_connected() {
    use nb_sim::onnx::coupling::{ModelInstance, Step};
    use nb_sim::serialize::{ModelInput, SegmentRef};

    let path = lib("demos/seizure_control.ncl");
    let scene = scene_from_linked(&link_blocking(&path).unwrap(), &[]).unwrap();
    // One network: 16 excitatory cells and 4 interneurons, and a canvas to
    // stimulate the excitatory cells.
    assert_eq!(scene.neurons.len(), 20);
    assert_eq!(scene.models.len(), 1);
    let names: Vec<&str> = scene.canvases.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["stimulate"]);
    let model = &scene.models[0];
    let switch = model.inputs.iter().position(|i| matches!(i, ModelInput::Switch { initial: true, .. })).expect("a switch, on");
    let bytes = std::fs::read(nb_nickel::resolve_path(&path, &model.url)).unwrap();
    let program = std::sync::Arc::new(nb_sim::onnx::Program::from_bytes(&bytes, Default::default()).unwrap());
    let mut instance = ModelInstance::bind(program, model.clone()).unwrap();

    let stim = |instance: &mut ModelInstance, connected: bool, v: &dyn Fn(u32) -> f32| {
        instance.set_control(switch, f32::from(u8::from(connected)));
        let volts = (0..20).map(|n| (SegmentRef { neuron: n, segment: 1 }, v(n))).collect();
        let Step::Ran(effects) = instance.step(&MapSim(volts)).unwrap() else { panic!("not ready") };
        // Into the interneurons, neurons 16-19.
        assert!(effects.currents.iter().all(|(t, _)| (16..20).contains(&t.neuron)), "{effects:?}");
        effects.currents.iter().map(|c| c.1).fold(0.0, f32::max)
    };
    let storming = |run: usize| if run % 2 == 0 { 30.0 } else { -80.0 };
    // At rest, including the very first run, nothing.
    for _ in 0..20 {
        assert!(stim(&mut instance, true, &|_| -92.0) < 1.0);
    }
    // Disconnected, a storm stimulates nothing.
    for run in 0..40 {
        assert!(stim(&mut instance, false, &|_| storming(run)) < 1e-3);
    }
    // Connected again mid-storm: a full burst.
    let mut peak = 0.0f32;
    for run in 0..40 {
        peak = peak.max(stim(&mut instance, true, &|_| storming(run)));
    }
    assert!(peak > 0.9 * 80.0, "{peak}");
    // Quiet again: the burst lingers (100 ms at 0.5 ms a run), then fades.
    let after: Vec<f32> = (0..2000).map(|_| stim(&mut instance, true, &|_| -92.0)).collect();
    assert!(after[200] > 10.0 && after[1999] < 1.0, "{} {}", after[200], after[1999]);
}

#[test]
fn twin_fit_demo_scales_the_twin_from_the_patient_voltage() {
    use nb_sim::onnx::coupling::{ModelInstance, Step};
    use nb_sim::serialize::SegmentRef;

    let path = lib("demos/twin_fit.ncl");
    let linked = link_blocking(&path).unwrap();
    let scene = scene_from_linked(&linked, &[Override::number("params.hidden_na", 0.6)]).unwrap();
    // Patient, twin and default cell; only the patient's Na density moved.
    assert_eq!(scene.neurons.len(), 3);
    let na = |n: usize| scene.neurons[n].neuron.membranes[0].membrane_channels[0].siemens_per_square_cm;
    assert!((na(0) - 0.6 * na(2)).abs() < 1e-6 && na(1) == na(2), "{} {} {}", na(0), na(1), na(2));

    let model = &scene.models[0];
    let bytes = std::fs::read(nb_nickel::resolve_path(&path, &model.url)).unwrap();
    let program = std::sync::Arc::new(nb_sim::onnx::Program::from_bytes(&bytes, Default::default()).unwrap());
    let mut instance = ModelInstance::bind(program, model.clone()).unwrap();
    // A crude spike train every 10 ms (one run is 0.5 ms), for 2 s.
    let mut last = None;
    for run in 0..4000 {
        let v = if run % 20 < 2 { 40.0 } else { -70.0 + (run % 20) as f32 };
        let sim = MapSim((0..3).map(|n| (SegmentRef { neuron: n, segment: 1 }, v)).collect());
        let Step::Ran(effects) = instance.step(&sim).unwrap() else { panic!("not ready") };
        last = Some(effects);
    }
    // Only the twin's Na (channel 0) and K (channel 1), within the model's clip.
    let scales = last.unwrap().conductance_scales;
    assert_eq!(scales.iter().map(|(t, c, _)| (t.neuron, *c)).collect::<Vec<_>>(), [(1, Some(0)), (1, Some(1))]);
    assert!(scales.iter().all(|(.., f)| (0.3..=2.1).contains(f)), "{scales:?}");
}

#[test]
fn thalamic_gate_demo_lets_arousal_close_the_k_leak_and_reticular_synapses() {
    use nb_sim::onnx::coupling::{ModelInstance, Step};
    use nb_sim::serialize::{ModelInput, SegmentRef};

    let path = lib("demos/thalamic_gate.ncl");
    let scene = scene_from_linked(&link_blocking(&path).unwrap(), &[]).unwrap();
    // 784 relay cells, 784 cortical cells, a reticular cell, 10 digit cells.
    assert_eq!(scene.neurons.len(), 2 * 784 + 1 + 10);
    // The reticular synapses come first, then relay -> cortex.
    assert_eq!(scene.synapses.len(), 2 * 784);
    assert!(scene.synapses[..784].iter().all(|s| s.pre_neuron == 1568));
    let load = |i: usize| {
        let model = &scene.models[i];
        let bytes = std::fs::read(nb_nickel::resolve_path(&path, &model.url)).unwrap();
        let program = std::sync::Arc::new(nb_sim::onnx::Program::from_bytes(&bytes, Default::default()).unwrap());
        ModelInstance::bind(program, model.clone()).unwrap()
    };
    let mut brain = load(0);
    load(1); // the CNN binds to the cortical cells

    assert!(matches!(&brain.spec.inputs[0], ModelInput::Slider { initial, .. } if *initial == 1.0));
    /// Voltages, and the relay cells' seven channels.
    struct Relay(MapSim);
    impl nb_sim::onnx::coupling::SimState for Relay {
        fn voltage_mv(&self, segment: SegmentRef) -> Option<f32> {
            self.0.voltage_mv(segment)
        }
        fn time_sec(&self) -> f32 {
            0.0
        }
        fn channel_count(&self, segment: SegmentRef) -> Option<usize> {
            self.0.voltage_mv(segment).map(|_| if segment.neuron < 784 { 7 } else { 1 })
        }
        fn has_synapse(&self, index: u32) -> bool {
            index < 2 * 784
        }
    }
    let volts = Relay(MapSim((0..1579).map(|n| (SegmentRef { neuron: n, segment: 1 }, -70.0)).collect()));
    let mut at = |arousal: f32| {
        brain.set_control(0, arousal);
        let Step::Ran(effects) = brain.step(&volts).unwrap() else { panic!("not ready") };
        // Every relay cell's K+ leak (channel 4), every reticular synapse.
        assert_eq!(effects.conductance_scales.len(), 784);
        assert!(effects.conductance_scales.iter().all(|(t, c, _)| t.neuron < 784 && *c == Some(4)));
        assert_eq!(effects.synapse_gains.iter().map(|g| g.0).collect::<Vec<_>>(), (0..784).collect::<Vec<_>>());
        (effects.conductance_scales[0].2, effects.synapse_gains[0].1)
    };
    assert_eq!(at(1.0), (0.0, 0.0), "awake: leak closed, reticular inhibition off");
    assert_eq!(at(0.0), (1.0, 1.0), "asleep: both on");
    assert_eq!(at(0.25), (0.75, 0.75));
}

#[test]
fn digits_transfer_demo_teaches_hidden_and_output_cells_with_target_rates() {
    use nb_sim::onnx::coupling::{ModelInstance, SimState, Step};
    use nb_sim::serialize::SegmentRef;

    /// Every segment exists; the `digits` canvas shows one image.
    struct Showing(Vec<f32>);
    impl SimState for Showing {
        fn voltage_mv(&self, _: SegmentRef) -> Option<f32> { Some(-64.0) }
        fn time_sec(&self) -> f32 { 0.0 }
        fn channel_count(&self, _: SegmentRef) -> Option<usize> { Some(4) }
        fn has_synapse(&self, _: u32) -> bool { true }
        fn canvas(&self, name: &str) -> Option<&[f32]> { (name == "digits").then_some(&self.0[..]) }
    }

    let path = lib("demos/digits_transfer.ncl");
    let linked = link_blocking(&path).unwrap();
    let scene = scene_from_linked(&linked, &[]).unwrap();
    // 64 input cells and the always-on cell, their partners, 32 hidden cells
    // and partners, 10 output cells.
    assert_eq!(scene.neurons.len(), 65 + 65 + 32 + 32 + 10);
    // Plastic excitation and inhibition into both layers, and the fixed
    // synapses onto the partners.
    assert_eq!(scene.synapses.len(), 2 * 65 * 32 + 2 * 33 * 10 + 65 + 32);
    let plastic = scene.synapses.iter().filter(|s| s.synapse_membranes.supervised.as_ref().is_some_and(|p| p.learning_rate != 0.0)).count();
    assert_eq!(plastic, 2 * 65 * 32 + 2 * 33 * 10);
    let canvas = &scene.canvases[0];
    assert_eq!((canvas.frames.len(), canvas.labels.len()), (300, 300));

    let model = &scene.models[0];
    let bytes = std::fs::read(nb_nickel::resolve_path(&path, &model.url)).unwrap();
    let program = std::sync::Arc::new(nb_sim::onnx::Program::from_bytes(&bytes, Default::default()).unwrap());
    let mut instance = ModelInstance::bind(program, model.clone()).unwrap();
    let (first_hidden, first_digit) = (130, 194);
    let mut right = 0;
    for (frame, label) in canvas.frames.iter().zip(&canvas.labels).take(40) {
        let Step::Ran(effects) = instance.step(&Showing(frame.clone())).unwrap() else { panic!("not ready") };
        assert!(effects.currents.is_empty(), "the teacher injects nothing");
        let rate = |neuron: u32| effects.target_rates.iter().find(|(t, _)| t.neuron == neuron).map(|t| t.1).unwrap();
        // Hidden targets are binary: off or the full rate.
        let hidden: Vec<f32> = (0..32).map(|h| rate(first_hidden + h)).collect();
        assert!(hidden.iter().all(|r| *r < 1.0 || *r > 99.0), "{hidden:?}");
        assert!(hidden.iter().any(|r| *r > 99.0) && hidden.iter().any(|r| *r < 1.0));
        // One output cell is asked to fire: the ANN's answer.
        let outputs: Vec<f32> = (0..10).map(|d| rate(first_digit + d)).collect();
        let answer = outputs.iter().position(|r| *r > 90.0).expect("an answer");
        assert!(outputs.iter().enumerate().all(|(d, r)| d == answer || *r < 10.0), "{outputs:?}");
        right += usize::from(answer as u32 == *label);
    }
    assert!(right >= 39, "the teacher knows its training images: {right}/40");

    // Without the teacher there is no model; the wave adds an interneuron
    // per layer that inhibits every cell of it.
    let alone = scene_from_linked(&linked, &[Override::number("params.teacher", 0.0), Override::number("params.wave", 1.0)]).unwrap();
    assert!(alone.models.is_empty());
    assert_eq!(alone.neurons.len(), scene.neurons.len() + 3);
    assert_eq!(alone.synapses.len(), scene.synapses.len() + 65 + 32 + 10);
}
