<script setup>
import { onMounted, ref } from 'vue'
import { getEvaluation } from '../api/client.js'

const data = ref(null)
const error = ref('')
const aucData = ref(null)
const aucError = ref('')
const classNames = ['Weak Match', 'Medium Match', 'Strong Match']
const aucClassNames = ['Weak', 'Medium', 'Strong']

function pct(value) {
  return `${(value * 100).toFixed(1)}%`
}

function spread(metric) {
  return `${pct(metric.mean)} ± ${pct(metric.std)}`
}

function strongMatchInsight() {
  const strong = data.value?.per_class['Strong Match']
  if (!strong) return ''
  const precision = pct(strong.precision.mean)
  const recall = pct(strong.recall.mean)
  if (strong.precision.mean > strong.recall.mean) {
    return `Strong Match predictions are conservative: ${precision} precision means predicted Strong matches are usually correct, while ${recall} recall means some actual Strong matches are missed.`
  }
  return `Strong Match precision is ${precision} and recall is ${recall} on the balanced test runs.`
}

onMounted(async () => {
  try {
    data.value = await getEvaluation()
  } catch (requestError) {
    error.value = requestError.message
  }

  try {
    const response = await fetch('/auc_summary.json')
    if (!response.ok) throw new Error(`Could not load ROC AUC results (${response.status}).`)
    aucData.value = await response.json()
  } catch (requestError) {
    aucError.value = requestError.message
  }
})
</script>

<template>
  <div class="performance-page">
    <header class="performance-header">
      <div>
        <span class="performance-eyebrow">CAREERLENS MODEL REPORT</span>
        <h1>Model performance</h1>
        <p>Compare classification quality, consistency, and class-level behavior across the saved models.</p>
      </div>
      <div v-if="data" class="run-count-card">
        <strong>{{ data.seeds.length }}</strong>
        <span>evaluation runs</span>
      </div>
    </header>

    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-else-if="!data" class="card muted">Loading results…</p>

    <template v-else>
      <section class="performance-card" aria-labelledby="models-heading">
        <div class="performance-section-heading">
          <div>
            <span class="section-kicker">BENCHMARK</span>
            <h2 id="models-heading">Model comparison</h2>
            <p class="muted">Mean ± standard deviation across the same balanced test splits.</p>
          </div>
          <span class="best-model-note">Selected by training CV macro F1</span>
        </div>
        <div class="table-wrap performance-table-wrap">
          <table class="performance-table">
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Training CV<br />macro F1</th>
                <th class="num">Test<br />accuracy</th>
                <th class="num">Test<br />macro F1</th>
                <th class="num">Macro F1 by run</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="model in data.models" :key="model.letter" :class="{ 'best-model-row': model.letter === data.best }">
                <td>
                  <div class="model-cell">
                    <span class="model-avatar">{{ model.letter }}</span>
                    <span class="model-title">Model {{ model.letter }}<span v-if="model.letter === data.best" class="best-badge">Best</span><small>{{ model.candidate }}</small></span>
                  </div>
                </td>
                <td class="num metric-cell">{{ spread(model.cv_macro_f1) }}</td>
                <td class="num metric-cell">{{ spread(model.summary.accuracy) }}</td>
                <td class="num metric-cell metric-primary">{{ spread(model.summary.macro_f1) }}</td>
                <td class="num run-values">{{ model.macro_f1_per_seed.map((v) => pct(v)).join(' · ') }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="method-note">Test accuracy and F1 use class-adjusted predictions. Balanced test scores are useful for comparing classes, but do not represent real-world class prevalence.</p>
      </section>

      <section class="performance-card" aria-labelledby="class-heading">
        <div class="performance-section-heading">
          <div>
            <span class="section-kicker">CLASS BREAKDOWN</span>
            <h2 id="class-heading">Selected model: {{ data.best }}</h2>
            <p class="muted">Per-class results across test runs, shown as mean ± standard deviation.</p>
          </div>
          <span class="best-badge selected-badge">Best model</span>
        </div>
        <div class="table-wrap performance-table-wrap">
          <table class="performance-table class-performance-table">
            <thead>
              <tr>
                <th>Match level</th>
                <th class="num">Precision</th>
                <th class="num">Recall</th>
                <th class="num">F1 score</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="name in classNames" :key="name">
                <td><span class="class-indicator" :class="name.toLowerCase().split(' ')[0]"></span>{{ name }}</td>
                <td class="num metric-cell">{{ spread(data.per_class[name].precision) }}</td>
                <td class="num metric-cell">{{ spread(data.per_class[name].recall) }}</td>
                <td class="num metric-cell metric-primary">{{ spread(data.per_class[name].f1) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="performance-insight">
          <span class="insight-mark" aria-hidden="true">i</span>
          <p>{{ strongMatchInsight() }}</p>
        </div>
      </section>

      <section class="performance-card" aria-labelledby="charts-heading">
        <div class="performance-section-heading">
          <div>
            <span class="section-kicker">VISUAL ANALYSIS</span>
            <h2 id="charts-heading">Performance charts</h2>
            <p class="muted">A quick visual summary of overall scores and class-level errors.</p>
          </div>
        </div>
        <div class="performance-chart-grid">
          <figure class="performance-figure">
            <figcaption><strong>Test performance</strong><span>Mean ± SD across {{ data.seeds.length }} runs</span></figcaption>
            <img class="chart" :src="`data:image/png;base64,${data.charts.benchmark}`" alt="Best model test performance across runs" />
          </figure>
          <figure class="performance-figure">
            <figcaption><strong>Confusion matrix</strong><span>Selected model on primary test split</span></figcaption>
            <img class="chart" :src="`data:image/png;base64,${data.charts.confusion_matrix}`" alt="Confusion matrix for the selected model" />
          </figure>
        </div>
      </section>
    </template>

    <section class="performance-card" aria-labelledby="auc-heading">
      <div class="performance-section-heading">
        <div>
          <span class="section-kicker">RANKING QUALITY</span>
          <h2 id="auc-heading">ROC AUC results</h2>
          <p class="muted">One-vs-rest AUC on the seed-42 holdout using saved models. This is a single-seed result, not a five-seed average.</p>
        </div>
        <span class="single-run-badge">Seed 42 · single holdout</span>
      </div>
      <p v-if="aucError" class="error" role="alert">{{ aucError }}</p>
      <p v-else-if="!aucData" class="muted">Loading ROC AUC results…</p>
      <template v-else>
        <div class="table-wrap performance-table-wrap">
          <table class="performance-table">
            <thead>
              <tr>
                <th>Model</th>
                <th v-for="name in aucClassNames" :key="name" class="num">{{ name }} AUC</th>
                <th class="num">Macro AUC</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(model, letter) in aucData" :key="letter">
                <td><div class="model-cell"><span class="model-avatar">{{ letter }}</span><span class="model-title">Model {{ letter }}<small>{{ model.candidate }}</small></span></div></td>
                <td v-for="name in aucClassNames" :key="name" class="num metric-cell">{{ model[name].auc.toFixed(4) }}</td>
                <td class="num metric-cell metric-primary">{{ model.macro.auc.toFixed(4) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="auc-chart-grid">
          <figure class="performance-figure">
            <figcaption><strong>ROC curves</strong><span>One-vs-rest across models</span></figcaption>
            <img class="chart" src="/auc/roc_auc_curves_seed42.png" alt="ROC curves for Weak, Medium, and Strong classes across all saved models" />
          </figure>
          <figure class="performance-figure">
            <figcaption><strong>Per-class AUC</strong><span>Comparison across saved models</span></figcaption>
            <img class="chart" src="/auc/roc_auc_class_comparison_seed42.png" alt="Per-class ROC AUC comparison across saved models" />
          </figure>
          <figure class="performance-figure">
            <figcaption><strong>Macro AUC</strong><span>Overall ranking performance</span></figcaption>
            <img class="chart" src="/auc/roc_auc_macro_comparison_seed42.png" alt="Macro ROC AUC comparison across saved models" />
          </figure>
          <figure class="performance-figure">
            <figcaption><strong>AUC heatmap</strong><span>Class and macro scores</span></figcaption>
            <img class="chart" src="/auc/roc_auc_heatmap_seed42.png" alt="Heatmap of class and macro ROC AUC by model" />
          </figure>
        </div>
        <div class="performance-section-heading individual-heading">
          <div><h3>Individual model ROC curves</h3><p class="muted">Class-level ranking performance for each saved model.</p></div>
        </div>
        <div class="auc-chart-grid">
          <figure v-for="(model, letter) in aucData" :key="letter" class="performance-figure">
            <figcaption><strong>Model {{ letter }}</strong><span>{{ model.candidate }}</span></figcaption>
            <img class="chart" :src="`/auc/roc_auc_model_${letter}_seed42.png`" :alt="`One-vs-rest ROC curves for model ${letter}, ${model.candidate}`" />
          </figure>
        </div>
      </template>
    </section>
  </div>
</template>
