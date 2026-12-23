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
      dflash2: Boolean(config.dflash2),
      moe_heat_profile: Boolean(config.moeFprof),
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
      kv_vram_budget_bytes: health.kv_vram_budget_bytes,
      kv_page_ins: health.kv_page_ins,
      kv_page_outs: health.kv_page_outs,
      nvme_kv_bytes: health.nvme_kv_bytes,
      host_kv_bytes: health.host_kv_bytes,
      host_kv_budget_bytes: health.host_kv_budget_bytes,
      host_checkpoint_budget_bytes: health.host_checkpoint_budget_bytes,
      gdn_state_dtype: health.gdn_state_dtype,
      speculative_mode: health.speculative_mode,
      spec_accept_rate: health.spec_accept_rate,
      mtp_graph_draft: health.mtp_graph_draft,
      mtp_graph_verify: health.mtp_graph_verify,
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
      moe_window_bytes: placement.moe_window_bytes,
      moe_windows: placement.moe_windows,
      moe_pcie_frac: placement.moe_pcie_frac,
      tier3_ssd_bytes: placement.tier3_ssd_bytes,
      tier3_ram_lru_bytes: placement.tier3_ram_lru_bytes,
      storage_read_256k_gbps: placement.storage_read_256k_gbps,
    },
  }, null, 2)
}
