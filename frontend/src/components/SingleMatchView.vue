<script setup>
import { onMounted, ref } from 'vue'
import { analyze, getModels, getSample } from '../api/client.js'

const inputMode = ref('upload')
const file = ref(null)
const resumeText = ref('')
const jobDescription = ref('')
const models = ref([])
const selectedModel = ref('')
const loading = ref(false)
const error = ref('')
const result = ref(null)

onMounted(async () => {
  try {
    models.value = await getModels()
    const best = models.value.find((model) => model.is_best) ?? models.value[0]
    selectedModel.value = best?.letter ?? ''
  } catch (requestError) {
    error.value = requestError.message
  }
})

function onFileChange(event) {
  file.value = event.target.files?.[0] ?? null
}

async function loadSample() {
  error.value = ''
  try {
    const sample = await getSample()
    inputMode.value = 'paste'
    resumeText.value = sample.resume_text
    jobDescription.value = sample.job_description
  } catch (requestError) {
    error.value = requestError.message
  }
}

async function submit() {
  error.value = ''
  if (inputMode.value === 'upload' && !file.value) {
    error.value = 'Choose a PDF resume to continue.'
    return
  }
  if (inputMode.value === 'paste' && !resumeText.value.trim()) {
    error.value = 'Paste the resume text to continue.'
    return
  }
  if (!jobDescription.value.trim()) {
    error.value = 'Paste the job description to continue.'
    return
  }
  loading.value = true
  try {
    result.value = await analyze({
      file: inputMode.value === 'upload' ? file.value : null,
      text: inputMode.value === 'paste' ? resumeText.value : '',
      jobDescription: jobDescription.value,
      model: selectedModel.value,
    })
  } catch (requestError) {
    error.value = requestError.message
    result.value = null
  } finally {
    loading.value = false
  }
}

function percent(value) {
  return `${Math.round(value * 100)}%`
}

function likelihoodSummary(value) {
  if (value < 0.2) return 'Your resume is a weak match for this role'
  if (value < 0.6) return 'Your resume is a partial match'
  return 'Your resume is a strong match'
}

function learningSummary(result) {
  const required = result.missing_skills.length
  const prerequisites = result.learning_plan.steps.filter((step) => step.kind === 'prerequisite').length
  const hours = result.learning_plan.total_hours
  const requiredLabel = `${required} required ${required === 1 ? 'skill' : 'skills'}`
  const prerequisiteLabel = `${prerequisites} ${prerequisites === 1 ? 'prerequisite' : 'prerequisites'}`
  return `Learn ${requiredLabel} plus ${prerequisiteLabel} (${hours} ${hours === 1 ? 'hour' : 'hours'}).`
}
</script>

<template>
  <div class="grid">
    <section class="card stack" aria-labelledby="input-heading">
      <h2 id="input-heading">Your resume and the job</h2>

      <div class="actions">
        <div class="toggle" role="group" aria-label="Resume input">
          <button :aria-pressed="inputMode === 'upload'" @click="inputMode = 'upload'">Upload PDF</button>
          <button :aria-pressed="inputMode === 'paste'" @click="inputMode = 'paste'">Paste text</button>
        </div>
        <button class="btn" @click="loadSample">Load sample</button>
      </div>

      <div v-if="inputMode === 'upload'">
        <label for="resume-file">Resume (PDF)</label>
        <input id="resume-file" type="file" accept="application/pdf" @change="onFileChange" />
      </div>
      <div v-else>
        <label for="resume-text">Resume text</label>
        <textarea id="resume-text" v-model="resumeText" placeholder="Paste the resume text here"></textarea>
      </div>

      <div>
        <label for="job-description">Job description</label>
        <textarea id="job-description" v-model="jobDescription" placeholder="Paste the job description here"></textarea>
      </div>

      <div v-if="models.length">
        <label for="model-select">Model to test</label>
        <select id="model-select" v-model="selectedModel" class="select">
          <option v-for="model in models" :key="model.letter" :value="model.letter">
            {{ model.label }}{{ model.is_best ? ' (best)' : '' }}
          </option>
        </select>
      </div>

      <div class="actions">
        <button class="btn primary" :disabled="loading" @click="submit">
          {{ loading ? 'Checking…' : 'Check my chances' }}
        </button>
      </div>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
    </section>

    <section class="stack" aria-live="polite">
      <p v-if="!result && !loading" class="card muted">
        Add your resume and a job description, then select Check my chances.
      </p>
      <p v-if="loading" class="card muted">Checking…</p>

      <template v-if="result">
        <div class="card stack">
          <p class="kpi-value">{{ likelihoodSummary(result.likelihood) }}</p>
          <div class="kpi-label">Your chance of getting this job</div>
          <div class="big-number">{{ percent(result.likelihood) }}</div>
        </div>

        <div class="card stack">
          <div class="kpi-label">Your experience</div>
          <p>{{ result.experience_summary }}</p>
        </div>

        <div class="card stack">
          <div class="kpi-label">Skills you are missing</div>
          <template v-if="result.learning_plan.steps.length">
            <p class="muted">{{ learningSummary(result) }}</p>
            <ol class="plain-list">
              <li v-for="step in result.learning_plan.steps" :key="step.skill">
                <strong>{{ step.skill }}</strong>
                <span class="step-type">{{ step.kind === 'required' ? 'Job skill' : 'Prerequisite' }}</span>
                <span class="muted"> · {{ step.hours }} hours</span>
              </li>
            </ol>
          </template>
          <p v-else>You have every skill this job asks for.</p>
          <p class="muted">
            You match {{ result.matched_skills.length }} of
            {{ result.matched_skills.length + result.missing_skills.length }} required skills.
          </p>
        </div>
      </template>
    </section>
  </div>
</template>
