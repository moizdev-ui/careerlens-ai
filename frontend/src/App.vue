<script setup>
import { ref } from 'vue'
import MatchView from './components/SingleMatchView.vue'
import PerformanceView from './components/PerformanceView.vue'

const views = {
  match: { label: 'Match', component: MatchView },
  performance: { label: 'Performance', component: PerformanceView },
}
const current = ref(window.location.hash === '#performance' ? 'performance' : 'match')

function selectView(key) {
  current.value = key
  window.history.replaceState(null, '', key === 'performance' ? '#performance' : window.location.pathname + window.location.search)
}
</script>

<template>
  <header class="topbar">
    <div class="container">
      <div class="brand">CareerLens AI</div>
      <nav class="nav" aria-label="Main">
        <button
          v-for="(view, key) in views"
          :key="key"
          :aria-current="current === key ? 'page' : undefined"
          @click="selectView(key)"
        >
          {{ view.label }}
        </button>
      </nav>
    </div>
  </header>
  <main class="container">
    <component :is="views[current].component" />
  </main>
</template>
