import { mkdirSync } from 'node:fs'
import { spawnSync } from 'node:child_process'

const windows = process.platform === 'win32'
const executable = 'build/fusionrt-launcher' + (windows ? '.exe' : '')
const flags = windows ? '-s -w -H=windowsgui' : '-s -w'
mkdirSync('build', { recursive: true })
const result = spawnSync('go', ['build', '-trimpath', '-ldflags', flags, '-o', executable, '.'], { stdio: 'inherit' })
if (result.error) throw result.error
if (result.status !== 0) process.exit(result.status ?? 1)
console.log(executable)
