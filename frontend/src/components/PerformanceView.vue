<script setup>
import { onMounted, ref } from 'vue'
import { getEvaluation } from '../api/client.js'

const data = ref(null)
const error = ref('')
const classNames = ['Weak Match', 'Medium Match', 'Strong Match']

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
})
</script>

<template>
  <div class="stack">
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-else-if="!data" class="card muted">Loading results…</p>

    <template v-else>
      <section class="card stack">
        <h2>Models tested</h2>
        <p class="muted">
          The best model is selected by unweighted cross-validated macro F1 on training data. Test
          accuracy and F1 use class-adjusted predictions, with weights tuned from out-of-fold training
          predictions. Each model uses the same balanced test set for each of {{ data.seeds.length }} runs;
          scores are mean ± standard deviation. Balanced test scores do not represent real-world class prevalence.
        </p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Training CV macro F1</th>
                <th class="num">Test accuracy</th>
                <th class="num">Test macro F1</th>
                <th class="num">Test macro F1 per run</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="model in data.models" :key="model.letter">
                <td>
                  Model {{ model.letter }}
                  <span v-if="model.letter === data.best" class="pill">best</span>
                </td>
                <td class="num">{{ spread(model.cv_macro_f1) }}</td>
                <td class="num">{{ spread(model.summary.accuracy) }}</td>
                <td class="num">{{ spread(model.summary.macro_f1) }}</td>
                <td class="num">{{ model.macro_f1_per_seed.map((v) => pct(v)).join(', ') }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="card stack">
        <h2>Selected model ({{ data.best }}) by class, test runs (mean ± SD)</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Match level</th>
                <th class="num">Precision</th>
                <th class="num">Recall</th>
                <th class="num">F1</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="name in classNames" :key="name">
                <td>{{ name }}</td>
                <td class="num">{{ spread(data.per_class[name].precision) }}</td>
                <td class="num">{{ spread(data.per_class[name].recall) }}</td>
                <td class="num">{{ spread(data.per_class[name].f1) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="muted">{{ strongMatchInsight() }}</p>
      </section>

      <section class="card stack">
        <h2>Charts</h2>
        <div class="split-two">
          <img class="chart" :src="`data:image/png;base64,${data.charts.benchmark}`" alt="Best model across five runs" />
          <img class="chart" :src="`data:image/png;base64,${data.charts.confusion_matrix}`" alt="Confusion matrix for the best model" />
        </div>
      </section>
    </template>
  </div>
</template>
