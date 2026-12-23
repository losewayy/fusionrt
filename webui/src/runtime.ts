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
  lifecycle?: 'unloaded' | 'sleeping' | 'ready' | 'fatal_gpu_error'
  warmup_state?: 'idle' | 'warming' | 'complete' | 'error'
  warmup?: {
    pinned_l2_enabled: boolean
    pinned_l2_slots: number
    pinned_l2_target_slots: number
    pinned_l2_bytes: number
    pinned_l2_target_bytes: number
  }
  model: string
  backend: string
  api_port?: number
  graph_enabled?: boolean
  gpu_resident_experts?: number
  arch?: string
  device?: string
  engine_version?: string
  max_seq?: number
  max_active_tokens?: number
  kv_dtype?: string
  kv_dtype_requested?: string
  kv_bytes?: number
  kv_reserved_bytes?: number
  kv_vram_budget_bytes?: number
  kv_page_ins?: number
  kv_page_outs?: number
  nvme_kv_bytes?: number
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

export async function liveHealth() {
  const response = await fetch('/health', { signal: AbortSignal.timeout(5000) })
  if (response.ok) return await response.json() as Health
  if (response.status === 503) {
    const health = await response.json() as Health
    if (health.lifecycle === 'fatal_gpu_error') return health
  }
  return undefined
}
