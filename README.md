# Neuromorphic RRAM Simulator



A Python simulator for RRAM-based neuromorphic computing. It maps trained neural network weights onto a differential RRAM crossbar model and runs inference with a matrix-vector product that follows Ohm's and Kirchhoff's laws. It also includes an adaptive precision controller that selects among configurable conductance levels (default 64, 128, or 256) per input based on prediction confidence.



## Status



- Numpy backpropagation training (64-128-64-10 MLP on sklearn digits; 784-128-64-10 MLP on MNIST)

- Fixed-precision post-training quantization (64, 128, 256 levels)

- Adaptive precision controller with validation-tuned thresholds

- Crossbar pipeline using `CrossbarArray` devices (ideal device)

- Read-noise sweep (multiplicative, sigma 0 to 10%)

- Not yet modeled: device variation, drift, sneak paths, wire resistance, energy/power



## Installation



```bash

git clone https://github.com/Jasminerana23/neuromorphic_rram_simulator.git

cd neuromorphic_rram_simulator

pip install numpy scikit-learn

```



Python 3.8+ tested on Windows.



## Running experiments



Each script runs one experiment and prints results.



```bash

python train_backprop_numpy.py    # numpy training, sklearn digits

python quantize_baseline.py       # fixed 64/128/256 levels

python adaptive_controller.py     # adaptive controller

python multiseed.py               # 5 seeds, mean Â± std

python crossbar_pipeline.py       # weights mapped onto CrossbarArray devices

python crossbar_noise.py          # read-noise sweep

python mnist_numpy.py             # MNIST 784-input (downloads data on first run)

```



## Configuring an experiment

The command-line runner and the web interface both read these settings (see `configs/`):

```bash
rram-sim run configs/digits_default.json --out results.csv
```

| Key | Meaning |
|---|---|
| `levels` | Ascending conductance levels, default `[64, 128, 256]`. The first level is the cheap first pass that supplies the confidence; any number of levels works, e.g. `[4, 16, 64, 256]`. |
| `threshold_grids` | One candidate list per threshold (`len(levels) - 1` lists). Thresholds must strictly decrease. Alternatives: `threshold_grid` (one list shared by all thresholds), or the legacy `easy_grid` + `med_grid` for three levels. |
| `energy` | Assumed energy parameters: `v_read` (V), `t_read` (s), `e_adc_unit` (J). Defaults: 0.1, 1e-3, 1e-14. |

Each CSV row also records the fraction of samples in each tier and the assumption-based energy of every fixed level and of the adaptive policy. Energy values are relative comparisons from an assumed model, not measurements.

`configs/digits_low_levels.json` is an example with `[4, 16, 64, 256]`. Note that a differential pair stores `2L - 1` distinct weight values from `L` conductance levels per device.

## Bit-sliced precision switching

Re-running the array at a higher level count costs a full extra read. `slice_levels` switches precision with extra arrays instead:

```json
"slice_levels": [8, 4]
```

Slice 0 holds the weights at 8 levels (identical to a fixed 8-level array). Slice 1 holds the remaining quantization error at 4 levels, added digitally. Tier k is equivalent to a single array with `L_eq(k) - 1 = (L_eq(k-1) - 1) * 2 * (L_k - 1)` levels (`[8, 4]` gives 8 and 43).

Energy accounting is per layer. A sample that escalates changes the activations feeding layer 2 onwards, so those layers are read again with all slices; only layer 1 reuses its slice-0 result.

## ADC model

By default the energy model ties ADC bits to `log2(levels)`, which is optimistic: a real ADC must digitize the column sum, so its resolution is independent of the number of weight levels. Add an `adc` block to model that:

```json
"adc": {"bits": 6, "clip_percentile": 99.9}
```

Each array's column output is quantized to `bits` bits over a range calibrated as the given percentile of |output| on the training set (outputs beyond it saturate). `slice_bits` optionally sets bits per slice. With `adc`, the energy model charges ADC energy by `bits`, not by levels. Examples: `configs/digits_adc.json`, `configs/digits_sliced_adc.json`.

Finding on digits (10 seeds): accuracy needs at least 5 to 6 ADC bits; with ADC bits modelled independently, bit-sliced adaptive precision gives no energy saving over a fixed 16-level array at the same ADC bits, and ADC resolution is by far the larger energy lever. Array area, DAC cost and programming a second array are not modelled.

## Adaptive ADC resolution

```json
"array_levels": 16, "adc_tier_bits": [4, 6]
```

One 16-level array; every input is converted at 4 ADC bits first, and low-confidence inputs are processed again at 6 bits. The whole network is re-run for an escalated input (its hidden activations change), so the energy is `E(4) + f * E(6)`. Thresholds are tuned on validation as usual. Example: `configs/digits_adc_tiers.json`.

Finding on digits (10 seeds, noise 0 and 10%): [4, 6] reaches the accuracy of a fixed 5-bit ADC (difference within error) and sits above the interpolated fixed-design frontier. It saves ~30% energy when ADC energy dominates (about 4x the cell read energy), and costs 3 to 9% more when cell reads dominate. This rests on the assumed ADC energy scaling of 2^bits.

## Using your own weights



```python

import numpy as np

from crossbar_array import CrossbarArray



G_MIN, G_MAX = 1/100e3, 1/1e3   # 100 kOhm to 1 kOhm

LOAD = 1000.0



def map_weights(W, L=64):

&#x20;   Wmax = np.abs(W).max()

&#x20;   kp = np.round(np.maximum(W, 0) / Wmax * (L - 1))

&#x20;   kn = np.round(np.maximum(-W, 0) / Wmax * (L - 1))

&#x20;   Gp = G_MIN + (G_MAX - G_MIN) * kp / (L - 1)

&#x20;   Gn = G_MIN + (G_MAX - G_MIN) * kn / (L - 1)

&#x20;   return Gp, Gn, Wmax



def crossbar_matmul(a, Gp, Gn, Wmax):

&#x20;   rows, cols = Gp.shape

&#x20;   cp = CrossbarArray(rows=rows, cols=cols)

&#x20;   cn = CrossbarArray(rows=rows, cols=cols)

&#x20;   cp.set_weights(1.0 / Gp)

&#x20;   cn.set_weights(1.0 / Gn)

&#x20;   Gp_read = 1.0 / cp.get_weights()

&#x20;   Gn_read = 1.0 / cn.get_weights()

&#x20;   return (a @ (Gp_read - Gn_read)) * Wmax / (G_MAX - G_MIN)

```



## Limitations



- Training runs in numpy, not on the crossbar. Weights are mapped after training.

- `RRAMDevice.write()` switching model is not calibrated; weights are loaded with `set_weights()`.

- "Average levels" is a proxy for precision, not a measured energy or power result.

- Results are on an ideal device, plus multiplicative read noise only.

- `CrossbarArray` creates one object per device and is slow for large matrices; the pipeline uses vectorized math.



## Files



- `rram_device.py`: single RRAM device (resistance range, read, write)

- `crossbar_array.py`: crossbar of RRAM devices, forward pass, weight load

- `backpropagation.py`, `neuron_model.py`, `learning_rules.py`, `train_network.py`: earlier Week 2-3 components

- `train_backprop_numpy.py`, `quantize_baseline.py`, `adaptive_controller.py`, `multiseed.py`, `crossbar_pipeline.py`, `crossbar_noise.py`, `mnist_numpy.py`: experiment scripts



## License



MIT (see LICENSE)


