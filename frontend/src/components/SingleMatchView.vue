<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { analyze, getModels, getSample } from '../api/client.js'

const inputMode = ref('upload')
const file = ref(null)
const resumeText = ref('')
const jobDescription = ref('')
const models = ref([])
const selectedModel = ref('')
const modelMenuOpen = ref(false)
const modelDropdown = ref(null)
const modelTrigger = ref(null)
const selectedModelInfo = computed(() => models.value.find((model) => model.letter === selectedModel.value))
const loading = ref(false)
const error = ref('')
const result = ref(null)

function focusModelOption(index) {
  const options = modelDropdown.value?.querySelectorAll('[role="option"]')
  if (!options?.length) return
  options[Math.max(0, Math.min(index, options.length - 1))].focus()
}

function openModelMenu() {
  modelMenuOpen.value = true
  nextTick(() => {
    const selectedIndex = models.value.findIndex((model) => model.letter === selectedModel.value)
    focusModelOption(selectedIndex >= 0 ? selectedIndex : 0)
  })
}

function closeModelMenu(returnFocus = false) {
  modelMenuOpen.value = false
  if (returnFocus) nextTick(() => modelTrigger.value?.focus())
}

function onModelTriggerKeydown(event) {
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp' || event.key === 'Enter' || event.key === ' ') {
    event.preventDefault()
    if (!modelMenuOpen.value) openModelMenu()
  }
}

function onModelOptionKeydown(event, index) {
  if (event.key === 'ArrowDown') {
    event.preventDefault()
    focusModelOption((index + 1) % models.value.length)
  } else if (event.key === 'ArrowUp') {
    event.preventDefault()
    focusModelOption((index - 1 + models.value.length) % models.value.length)
  } else if (event.key === 'Home') {
    event.preventDefault()
    focusModelOption(0)
  } else if (event.key === 'End') {
    event.preventDefault()
    focusModelOption(models.value.length - 1)
  } else if (event.key === 'Escape') {
    event.preventDefault()
    closeModelMenu(true)
  } else if (event.key === 'Tab') {
    closeModelMenu()
  }
}

function chooseModel(letter) {
  selectedModel.value = letter
  closeModelMenu(true)
}

function onDocumentPointerDown(event) {
  if (modelMenuOpen.value && !modelDropdown.value?.contains(event.target)) closeModelMenu()
}

onMounted(async () => {
  document.addEventListener('pointerdown', onDocumentPointerDown)
  try {
    models.value = await getModels()
    const best = models.value.find((model) => model.is_best) ?? models.value[0]
    selectedModel.value = best?.letter ?? ''
  } catch (requestError) {
    error.value = requestError.message
  }
})

onBeforeUnmount(() => {
  document.removeEventListener('pointerdown', onDocumentPointerDown)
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

function tierClass(tier) {
  return tier.toLowerCase().split(' ')[0]
}

function skillCoverage(result) {
  const total = result.matched_skills.length + result.missing_skills.length
  return total ? Math.round((result.matched_skills.length / total) * 100) : 100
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
  <div class="match-page">
    <header class="match-intro">
      <h1>Resume match</h1>
    </header>

    <div class="grid match-layout">
      <section class="card stack match-form-card" aria-labelledby="input-heading">
        <div class="form-heading">
          <div>
            <h2 id="input-heading">Resume and job details</h2>
            <p class="muted">Start with your resume and the job you have in mind.</p>
          </div>
        </div>

        <div class="input-mode-row">
          <div class="toggle" role="group" aria-label="Resume input">
            <button :aria-pressed="inputMode === 'upload'" @click="inputMode = 'upload'">Upload PDF</button>
            <button :aria-pressed="inputMode === 'paste'" @click="inputMode = 'paste'">Paste text</button>
          </div>
          <button class="sample-button" @click="loadSample">
            <svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M10 2.5v15M2.5 10h15" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>
            Try sample
          </button>
        </div>

      <div v-if="inputMode === 'upload'" class="form-field">
        <label for="resume-file">Resume <span class="field-hint">PDF</span></label>
        <input id="resume-file" class="resume-file-input" type="file" accept="application/pdf" @change="onFileChange" />
      </div>
      <div v-else class="form-field">
        <label for="resume-text">Resume text <span class="field-hint">Your experience and skills</span></label>
        <textarea id="resume-text" v-model="resumeText" placeholder="Paste your resume text here…"></textarea>
      </div>

      <div class="form-field">
        <label for="job-description">Job description</label>
        <textarea id="job-description" v-model="jobDescription" placeholder="Paste the role description, qualifications, and skills…"></textarea>
      </div>

      <div v-if="models.length" class="model-picker-field">
        <label id="model-select-label">Model to test</label>
        <div ref="modelDropdown" class="model-dropdown">
          <button
            id="model-select"
            ref="modelTrigger"
            type="button"
            class="model-picker-trigger"
            aria-haspopup="listbox"
            :aria-expanded="modelMenuOpen"
            aria-labelledby="model-select-label model-select-value"
            aria-controls="model-select-options"
            @click="modelMenuOpen ? closeModelMenu() : openModelMenu()"
            @keydown="onModelTriggerKeydown"
          >
            <span id="model-select-value" class="model-picker-value">
              <span class="model-picker-avatar">{{ selectedModelInfo?.letter ?? '?' }}</span>
              <span>{{ selectedModelInfo?.label ?? 'Choose a model' }}<small v-if="selectedModelInfo?.is_best">Recommended</small></span>
            </span>
            <svg class="model-picker-chevron" :class="{ 'is-open': modelMenuOpen }" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <path d="m5 7.5 5 5 5-5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" />
            </svg>
          </button>
          <div v-if="modelMenuOpen" id="model-select-options" class="model-picker-menu" role="listbox" aria-labelledby="model-select-label">
            <div class="model-menu-heading">Select a model</div>
            <button
              v-for="(model, index) in models"
              :key="model.letter"
              type="button"
              class="model-picker-option"
              :class="{ 'is-selected': selectedModel === model.letter }"
              role="option"
              :aria-selected="selectedModel === model.letter"
              @click="chooseModel(model.letter)"
              @keydown="onModelOptionKeydown($event, index)"
            >
              <span class="model-picker-avatar">{{ model.letter }}</span>
              <span class="model-option-copy"><strong>{{ model.label }}</strong><small>{{ model.is_best ? 'Recommended model' : 'Alternative model' }}</small></span>
              <span v-if="selectedModel === model.letter" class="model-option-check" aria-hidden="true">✓</span>
            </button>
          </div>
        </div>
      </div>

      <div class="submit-row">
        <button class="btn primary submit-button" :disabled="loading" @click="submit">
          <span>{{ loading ? 'Analyzing…' : 'Analyze match' }}</span>
          <svg v-if="!loading" viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M4 10h12m-5-5 5 5-5 5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>
          <span v-else class="submit-spinner" aria-hidden="true"></span>
        </button>
      </div>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
    </section>

    <section class="match-output" aria-live="polite">
      <div v-if="!result && !loading" class="empty-state">
        <h2>Your results will appear here</h2>
        <p>Add a resume and job description, then analyze the match.</p>
      </div>
      <div v-if="loading" class="loading-state" role="status">
        <span class="loading-spinner" aria-hidden="true"></span>
        <strong>Analyzing match…</strong>
      </div>

      <template v-if="result">
        <div class="result-stack">
          <section class="result-hero" :class="`result-${tierClass(result.match_tier)}`" aria-labelledby="result-heading">
            <div class="result-hero-copy">
              <h2 id="result-heading">{{ likelihoodSummary(result.likelihood) }}</h2>
              <span class="result-tier">{{ result.match_tier }}</span>
            </div>
            <div class="result-score-block">
              <div class="result-score-label">Match score</div>
              <div class="result-score">{{ percent(result.likelihood) }}</div>
              <div class="result-meter" role="progressbar" :aria-valuenow="Math.round(result.likelihood * 100)" aria-valuemin="0" aria-valuemax="100" :aria-label="`Match score ${percent(result.likelihood)}`">
                <span :style="{ width: percent(result.likelihood) }"></span>
              </div>
              <span class="result-score-note">A guide, not a hiring guarantee</span>
            </div>
          </section>

          <section class="result-card" aria-labelledby="experience-heading">
            <div class="result-card-heading">
              <span class="result-icon" aria-hidden="true">01</span>
              <div>
                <h3 id="experience-heading">Experience comparison</h3>
                <p class="muted">How your experience compares with the role</p>
              </div>
            </div>
            <div class="experience-metrics">
              <div class="experience-metric">
                <span class="kpi-label">Your experience</span>
                <strong>{{ result.candidate_years }} <small>{{ result.candidate_years === 1 ? 'year' : 'years' }}</small></strong>
              </div>
              <div class="experience-divider" aria-hidden="true">→</div>
              <div class="experience-metric">
                <span class="kpi-label">Role asks for</span>
                <strong>{{ result.required_years > 0 ? `${result.required_years} ${result.required_years === 1 ? 'year' : 'years'}` : 'Not specified' }}</strong>
              </div>
              <p class="experience-summary">{{ result.experience_summary }}</p>
            </div>
          </section>

          <section class="result-card" aria-labelledby="skills-heading">
            <div class="result-card-heading result-skills-heading">
              <span class="result-icon" aria-hidden="true">02</span>
              <div>
                <h3 id="skills-heading">Your skill match</h3>
                <p class="muted">A practical view of matched skills and areas to build</p>
              </div>
              <div class="skill-count"><strong>{{ result.matched_skills.length }}</strong><span>of {{ result.matched_skills.length + result.missing_skills.length }} matched</span></div>
            </div>

            <div class="skill-coverage-track" role="progressbar" :aria-valuenow="skillCoverage(result)" aria-valuemin="0" aria-valuemax="100" :aria-label="`${skillCoverage(result)} percent of detected skills matched`">
              <span :style="{ width: `${skillCoverage(result)}%` }"></span>
            </div>

            <div v-if="result.matched_skills.length" class="skill-group">
              <span class="skill-group-label">Matched skills</span>
              <div class="skill-chips">
                <span v-for="skill in result.matched_skills" :key="skill" class="skill-chip matched-chip">{{ skill }}</span>
              </div>
            </div>

            <div class="skill-group">
              <span class="skill-group-label">{{ result.learning_plan.steps.length ? 'Skills to work on' : 'Looking good' }}</span>
              <p v-if="!result.learning_plan.steps.length" class="all-skills-message">You have every skill this job asks for.</p>
              <template v-else>
                <p class="muted learning-summary">{{ learningSummary(result) }}</p>
                <ol class="learning-list">
                  <li v-for="(step, index) in result.learning_plan.steps" :key="step.skill" class="learning-item">
                    <span class="learning-number">{{ String(index + 1).padStart(2, '0') }}</span>
                    <span class="learning-skill"><strong>{{ step.skill }}</strong><small>{{ step.kind === 'required' ? 'Required for this role' : 'Prerequisite skill' }}</small></span>
                    <span class="learning-hours">{{ step.hours }} <small>hrs</small></span>
                  </li>
                </ol>
                <div class="learning-total"><span>Estimated learning time</span><strong>{{ result.learning_plan.total_hours }} hours</strong></div>
              </template>
            </div>
          </section>
        </div>
      </template>
      </section>
    </div>
  </div>
</template>
