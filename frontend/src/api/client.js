const BASE = '/api'

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${BASE}${path}`, options)
  } catch {
    throw new Error('Cannot reach the CareerLens server. Check that the backend is running.')
  }
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = typeof body.detail === 'string' ? body.detail : 'Something went wrong. Please try again.'
    throw new Error(detail)
  }
  return body
}

export function getModels() {
  return request('/models')
}

export function getSample() {
  return request('/sample')
}

export function getEvaluation() {
  return request('/evaluation')
}

export function analyze({ file, text, jobDescription, model }) {
  const form = new FormData()
  if (file) form.append('cv_file', file)
  if (text) form.append('cv_text', text)
  form.append('job_description', jobDescription)
  if (model) form.append('model_choice', model)
  return request('/analyze', { method: 'POST', body: form })
}
