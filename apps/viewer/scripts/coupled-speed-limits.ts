// Runs in the browser through the viewer's development server.
import { SceneBuilder, Sim, initDevice } from '@skild-ai/steel-webgpu';

export async function coupledSpeedLimits() {
  const builder = new SceneBuilder({ gravity: [0, 0, 0], fps: 60 });
  for (const [i, mass] of [1, 25, 1].entries()) {
    const body = builder.addBody({ mass, inertia: [0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1] });
    builder.addJointPrismatic(i - 1, body, { axis: [1, 0, 0], ...(i < 2 ? { velocityLimit: 1, effortLimit: 1, targetKe: 1 } : {}) });
  }
  // The shape and broad-phase dispatches need a nonempty geometry batch.
  builder.addGroundPlane({ height: -10 });
  const device = await initDevice();
  try {
    for (const fused of [false, true]) {
      const scene = builder.finalize({
        solver: { substeps: 1, iterations: 32, drive_mode: 'rows', enable_joint_velocity_limits: true, fuse_joint_velocity_limits: fused },
      });
      // The second impulse releases the first upper bound as the second lower bound engages.
      for (const [impulse, rates] of [
        [
          [106, 104, 4],
          [1, 1, 2],
        ],
        [
          [-50, -52, -2],
          [-23 / 26, -1, -3 / 26],
        ],
      ]) {
        const sim = await Sim.create(device, scene);
        try {
          impulse.forEach((p, i) => sim.setJointForce(i, p * 60));
          rates.forEach((v, i) => sim.setJointTarget(i, v / 60));
          sim.step(1);
          const { jointQ, jointQd } = await sim.state();
          for (const [i, expected] of rates.entries()) {
            if (!(Math.abs(jointQd[i] - expected) < 2e-4 && Math.abs(jointQ[i] - expected / 60) < 1e-5)) {
              throw new Error(`fused=${fused}, DOF ${i}: q=${jointQ[i]}, qd=${jointQd[i]}, expected speed ${expected}`);
            }
          }
        } finally {
          sim.destroy();
        }
      }
    }
  } finally {
    device.destroy();
  }
}
