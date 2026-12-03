import { version as launcherVersion } from '../package.json'
import type { Runtime } from './runtime'

export function diagnosticText(runtime: Runtime) {
  const { config, health, phase } = runtime
  const placement = health?.placement

  return JSON.stringify({
    schema: 'fusionrt.diagnostics.v1',
    launcher_version: launcherVersion,
    engine_version: health?.engine_version,
    phase,
    device: health?.device,
    architecture: health?.arch,
    requested: config && {
      backend: config.backend,
      context: config.context,
      kv_dtype: config.kv,
      slots: config.slots,
      fit: config.fit,
      graph: config.graph,
      mtp: config.mtp,
      kv_vram_mib: config.kvVram,
      host_kv_mib: config.hostKV,
    },
    effective: health && {
      backend: health.backend,
      max_seq: health.max_seq,
      max_active_tokens: health.max_active_tokens,
      kv_dtype: health.kv_dtype,
      kv_bytes: health.kv_bytes,
      kv_reserved_bytes: health.kv_reserved_bytes,
      host_kv_bytes: health.host_kv_bytes,
      speculative_mode: health.speculative_mode,
      vision: health.vision,
    },
    placement: placement && {
      device_budget_bytes: placement.device_budget_bytes,
      required_device_bytes: placement.required_device_bytes,
      attached_device_bytes: placement.attached_device_bytes,
      total_layers: placement.total_layers,
      gpu_resident_layers: placement.gpu_resident_layers,
      host_streamed_weight_bytes: placement.host_streamed_weight_bytes,
      total_experts: placement.total_experts,
      gpu_resident_experts: placement.gpu_resident_experts,
    },
  }, null, 2)
}
