export type Model = { id: string; name: string; path: string; format: string; size: number }
export type Mode = 'auto' | 'on' | 'off'

export type LaunchConfig = {
  backend: 'cuda' | 'vulkan'
  context: number
  kv: string
  slots: number
  fit: Mode
  graph: Mode
  mtp: Mode
  kvVram: number
  hostKV: number
  vulkanDevice: number
}

export const reasoningModes = ['auto', 'none', 'minimal', 'low', 'medium', 'high'] as const
export type Reasoning = (typeof reasoningModes)[number]
export type Sampling = { temperature?: number; topP?: number; reasoning?: Reasoning }

export function setReasoning(sampling: Sampling, value: string) {
  const choice = reasoningModes.find((mode) => mode === value)
  if (choice) sampling.reasoning = choice === 'auto' ? undefined : choice
}

export type Placement = {
  schema: 'fusionrt.placement.v1'
  device_budget_bytes: number
  required_device_bytes: number
  attached_device_bytes: number
  total_layers: number
  gpu_resident_layers: number
  host_streamed_weight_bytes: number
  total_experts: number
  gpu_resident_experts: number
  kv_dtype: string
  max_seq: number
  max_active_tokens: number
  host_kv_budget_bytes?: number
  host_checkpoint_budget_bytes?: number
  moe_window_bytes?: number
  moe_windows?: number
  moe_pcie_frac?: number
  tier3_ssd_bytes?: number
  tier3_ram_lru_bytes?: number
  storage_read_256k_gbps?: number
  storage_rand4k_read_us?: number
}

export type Health = {
  model: string
  backend: string
  arch?: string
  device?: string
  engine_version?: string
  max_seq?: number
  max_active_tokens?: number
  kv_dtype?: string
  kv_dtype_requested?: string
  kv_bytes?: number
  kv_reserved_bytes?: number
  host_kv_bytes?: number
  scheduler_slots?: number
  speculative_mode?: string
  vision?: boolean
  placement?: Placement
  host_kv_budget_bytes?: number
  host_checkpoint_budget_bytes?: number
  gdn_state_dtype?: string
  moe_window_bytes?: number
  moe_windows?: number
  moe_pcie_frac?: number
  mtp_graph_draft?: number
  mtp_graph_verify?: number
  spec_accept_rate?: number
  spec_mean_accepted?: number
}

export type DiagnoseFinding = {
  id: string
  severity: 'critical' | 'warning' | 'info'
  title: string
  evidence: string
  recommendation: string
  impact_ms?: number
  impact_share?: number
}

export type DiagnoseReport = {
  schema_version: 'kernprobe.diagnose.v1'
  model?: string
  backend?: string
  mode?: string
  primary_bottleneck: string
  traced_wall_ms?: number
  findings: DiagnoseFinding[]
}

export type Runtime = {
  phase: 'idle' | 'loading' | 'ready' | 'error'
  model?: Model
  config?: LaunchConfig
  health?: Health
  error?: string
  warning?: string
  canRestore: boolean
  revision: number
}

export type Library = {
  models: Model[]
  directories: string[] | null
  profile: string
  presets: Record<string, LaunchConfig>
  engine: string
  platform: string
  defaults: LaunchConfig
}

export const kvTypes = ['auto', 'f32', 'f16', 'bf16', 'fp8', 'q8_0', 'k8v4', 'k4v4']

export function sizeLabel(size: number | undefined) {
  if (size == null || size < 0) return '—'
  const unit = size >= 2 ** 30 ? 'GiB' : 'MiB'
  return (size / (unit === 'GiB' ? 2 ** 30 : 2 ** 20)).toFixed(size ? 1 : 0) + ' ' + unit
}

export function percentLabel(ratio: number | undefined) {
  if (ratio == null || !Number.isFinite(ratio)) return '—'
  return (ratio * 100).toFixed(1) + '%'
}

export function bandwidthLabel(gbps: number | undefined) {
  if (gbps == null || !Number.isFinite(gbps)) return '—'
  return gbps.toFixed(2) + ' GB/s'
}

export function sameConfig(a: LaunchConfig, b: LaunchConfig) {
  return (Object.keys(a) as (keyof LaunchConfig)[]).every((key) => a[key] === b[key])
}

export function forBackend(config: LaunchConfig, backend: LaunchConfig['backend']): LaunchConfig {
  return backend === 'vulkan' ? { ...config, backend, fit: 'auto', graph: 'auto', kvVram: 0, hostKV: 0 } : { ...config, backend }
}

async function control<T>(route: string, body?: object, signal?: AbortSignal): Promise<T> {
  const response = await fetch('/api/launcher/' + route, {
    method: body !== undefined ? 'POST' : 'GET',
    headers: { 'X-FusionRT-Launcher': '1', 'Content-Type': 'application/json' },
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => null) as { error?: string } | null
    throw new Error(payload?.error || 'Launcher HTTP ' + response.status)
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export const launcher = {
  state: (signal?: AbortSignal) => control<Runtime>('state', undefined, signal),
  library: () => control<Library>('library'),
  scan: () => control<Library>('scan', {}),
  path: (kind: 'directory' | 'profile' | 'model', path: string, remove = false) => control<Library>('library', { kind, path, remove }),
  pick: (kind: 'directory' | 'profile' | 'model') => control<{ path: string }>('pick', { kind }),
  preflight: (modelId: string, config: LaunchConfig, signal: AbortSignal) => control<Placement>('preflight', { modelId, config }, signal),
  load: (modelId: string, config: LaunchConfig) => control<Runtime>('load', { modelId, config }),
  restore: () => control<Runtime>('restore', {}),
  unload: () => control<Runtime>('unload', {}),
  logs: () => control<string[]>('logs'),
  command: (modelId: string, config: LaunchConfig) => control<string[]>('command', { modelId, config }),
  quit: () => control<void>('quit', {}),
}

export async function liveHealth() {
  const response = await fetch('/health', { signal: AbortSignal.timeout(1500) })
  return response.ok ? await response.json() as Health : undefined
}

export function errorText(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}

export function formatCommand(args: string[], platform: string) {
  if (platform === 'windows') return '& ' + args.map((arg) => "'" + arg.replaceAll("'", "''") + "'").join(' ')
  return args.map((arg) => "'" + arg.replaceAll("'", "'\\''") + "'").join(' ')
}
