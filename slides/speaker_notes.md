# Presenter notes

## 1. Dissecting Multi-Head Attention

Start with the two invented sentences. The word satisfying appears in both. Hardly changes how the sentence is read. Attention allows a word representation to take context into account. Michel, Levy and Neubig ask which of those learned routes are still required once training is over. Their original benchmarks were MultiNLI and English–French translation. https://papers.nips.cc/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html

## 2. How a word gathers context

Token means a word or word piece. Every token has a representation. The query is how the current token searches, the keys are what it compares with, and the values are what it receives. The weights are one half, one quarter and one quarter. Multiply each value by its weight and add component by component. The example is constructed and does not come from a trained model. See the worked computation in Figure 1 of the report. https://papers.nips.cc/paper/7181-attention-is-all-you-need

## 3. Testing a head after training

Multi-head attention concatenates head outputs and projects them. In block-matrix form this is a sum of projected contributions. A scalar gate deletes one term. In the actual layer, the shared bias and residual route remain. The absolute gate derivative is a first-order sensitivity estimate, so we also measure actual removals. For iterative pruning, surviving heads are rescored after a step. https://papers.nips.cc/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html

## 4. Two heads reading the same sentence

The input is constructed. The special start summary token and sentence-end token are included. For seed 13 the pictured heads had the highest Taylor score in their respective layers. The full model's positive-minus-negative margin was 9.147, versus 9.119 and 8.906 after independently disabling the two heads. A head is removed for every token, so these differences cannot be attributed only to the row for but. The full tensor and rerun are saved in results/illustration_attention.npz and results/probe_interventions.json.

## 5. Choosing a removal budget for sentiment

BERT is a bidirectional encoder. It returns one sentiment judgment per review. The main iterative path uses seed 13. The full model got 504/512 on the selection sample. Requiring at least 499 selected 58 removals. At 72 removals it got only 498. No validation sentences were used to choose the pruning budget. The right-hand curves use the same 872 validation labels. Random averages three removal orders. See results/selection.json, results/evaluation.json and https://aclanthology.org/D13-1170/.

## 6. What changes behind the accuracy

Both right-hand changes use the selected 58-head mask. Negative is the human reference label on both. Crossing 0.5 upwards introduces a mistake while crossing downwards repairs one. These are the shortest examples in the corresponding transition categories, ties broken by original ID. The paired 95% interval for the accuracy change at 58 is −2.41 to +0.23 percentage points. Source: results/failure_analysis.json and results/analysis.json.

## 7. Removing the decoder’s source connection

BLEU measures corpus overlap of generated translations with the references and penalizes short outputs. Higher is better. Each family has six blocks of eight heads. Removing 24 from only one family always leaves 120 active heads in the whole model. The 9.13-point drop comes from losing access to source states in cross-attention. Complete decoded translations and model weights were not released. https://aclanthology.org/W16-3210/ https://github.com/Stevenlee206/project-58-dissecting-mha/tree/905699ad8b5feb800564ffa05cb1a3f3b9f162db

## 8. Layer scaling at a fixed removal budget

We reran six BERT masks to match the translation study's absolute-batch-gradient convention. BERT uses two matched batches of 64 in each of three calibration draws. Raw scores gain zero, four and three correct sentences. The paired interval for the mean BERT gain is −0.42 to +0.99 points. Read the two rows in their own units. Translation gains use unrounded scores. Source: results/integration/bert_score_scaling.json and https://github.com/Stevenlee206/project-58-dissecting-mha/tree/905699ad8b5feb800564ffa05cb1a3f3b9f162db

## 9. Ranking heads by the decision margin

Differentiating binary cross-entropy gives (p−y) times the margin derivative. Confident correct examples can have tiny loss derivatives. We rank by the absolute margin derivative and hold all other choices fixed. The highest budget improves mean accuracy from 86.05% to 87.77%. These paired intervals describe the three realized calibration masks and evaluation sentences. Source: results/analysis.json, results/calibration_analysis.json and research/protocol_amendment.json.

## 10. What head removal changes

Head count is an incomplete description of the intervention. Decide which predictions to preserve, identify the relevant pathway, and test actual removal. BERT predictions and CPU timings are available per configuration; translation uses one archived checkpoint's corpus summaries. The report gives methods, the language examples, and a matched comparison of scoring rules. Assigned paper: https://papers.nips.cc/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html  Translation study: https://github.com/Stevenlee206/project-58-dissecting-mha/tree/905699ad8b5feb800564ffa05cb1a3f3b9f162db
