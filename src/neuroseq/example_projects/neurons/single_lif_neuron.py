import brian2 as b2
import brian2.numpy_ as np

from neuroseq.project import Project
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.brian2.adapter import add_brian2_network


def single_lif_neuron() -> Project:
    project = Project()

    # define Brian2 model
    b2_model = add_brian2_network(project).model

    # parameters
    b2_model.define_parameter("v0", -70 * b2.mV)
    b2_model.define_parameter("tau", 10 * b2.ms)
    b2_model.define_parameter("Iext", 10 * b2.pA)
    b2_model.define_parameter("Rm", 100 * b2.Mohm)
    b2_model.define_parameter("sigma", 50 * b2.mV)

    eqs = """
             dv/dt = -(v-v0)/tau + Rm*Istim/tau : volt
             Istim = stimulus(t,i) : amp
          """
    # neuron group
    b2_model.define_neuronnumber("neuron", 1)
    b2_model.define_solver_method("neuron", "exponential_euler")
    b2_model.define_equation("neuron", eqs)
    b2_model.define_threshold("neuron", "v>10*mV")
    b2_model.define_reset("neuron", "v=-65*mV")
    b2_model.define_refractory("neuron", 2 * b2.ms)
    b2_model.define_dt("neuron", 0.1 * b2.ms)
    b2_model._assemble_neurongroup("neuron")

    # initial conditions
    b2_model.define_init("neuron", "v", 5 * b2.mV)

    # monitors
    b2_model.define_monitor_source("trace", "neuron")
    b2_model.define_monitor_type("trace", "StateMonitor")
    b2_model.define_monitor_variable("trace", "v")

    b2_model.define_monitor_source("mon", "neuron")
    b2_model.define_monitor_type("mon", "SpikeMonitor")
    b2_model.define_monitor_variable("mon", "v")

    # define stim arrays
    tfinal = 1000 * b2.ms

    stim = np.zeros((int(tfinal / b2.ms), 1), dtype="float")
    stim[:, :] = 0
    stim[200:300, :] = 1000
    stim_array = StimArray(
        name="stimulus",
        stim_type=StimType.External,
        values=stim,
        units="pA",
        dt=0.001,
    )
    project.add_stim_array(stim_array)

    return project
