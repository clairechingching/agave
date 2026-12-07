use {
    solana_program_runtime::invoke_context::InvokeContext,
    solana_sbpf::{program::BuiltinFunctionDefinition, vm::EncryptedHostAddressToEbpfVm},
    std::convert::Infallible,
};

/// SIMD-0645. Multiply two 128-bit values and return the low and high limbs in r0 and r2.
pub(crate) struct SyscallMulti3;

impl SyscallMulti3 {
    fn wrapping_product(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> u128 {
        let a = (u128::from(a_hi) << 64) | u128::from(a_lo);
        let b = (u128::from(b_hi) << 64) | u128::from(b_lo);
        a.wrapping_mul(b)
    }
}

impl<'a, 'b> BuiltinFunctionDefinition<InvokeContext<'a, 'b>> for SyscallMulti3 {
    type Error = Infallible;

    fn rust(
        _: &mut InvokeContext<'a, 'b>,
        a_lo: u64,
        a_hi: u64,
        b_lo: u64,
        b_hi: u64,
        _: u64,
    ) -> Result<u64, Self::Error> {
        Ok(Self::wrapping_product(a_lo, a_hi, b_lo, b_hi) as u64)
    }

    fn vm(
        mut vm: EncryptedHostAddressToEbpfVm<InvokeContext<'a, 'b>>,
        a_lo: u64,
        a_hi: u64,
        b_lo: u64,
        b_hi: u64,
        _: u64,
    ) {
        let product = Self::wrapping_product(a_lo, a_hi, b_lo, b_hi);
        // SAFETY: This callback owns the only live VM address used to access the VM.
        unsafe {
            vm.with_vm(|vm| {
                vm.set_interpreter_syscall_result(product as u64, (product >> 64) as u64);
            });
        }
    }

    #[cfg(all(not(target_os = "windows"), target_arch = "x86_64"))]
    fn codegen(jit: &mut solana_sbpf::program::JitCompiler<InvokeContext<'a, 'b>>) {
        use solana_sbpf::{
            jit::{OperandSize::S64, REGISTER_MAP, REGISTER_SCRATCH},
            x86::X86Instruction,
        };

        let [r0, r1, r2, r3, r4, ..] = REGISTER_MAP;
        // Low halves of a_lo * b_hi and a_hi * b_lo contribute to the high limb.
        jit.emit_ins(X86Instruction::mov(S64, r1, REGISTER_SCRATCH));
        jit.emit_ins(X86Instruction::alu_escaped(
            S64,
            1,
            0xaf,
            REGISTER_SCRATCH,
            r4,
            None,
        ));
        jit.emit_ins(X86Instruction::alu_escaped(S64, 1, 0xaf, r2, r3, None));
        jit.emit_ins(X86Instruction::alu(S64, 0x01, r2, REGISTER_SCRATCH, None));
        // Unsigned MUL writes the full a_lo * b_lo product to r2:r0 (RDX:RAX).
        jit.emit_ins(X86Instruction::mov(S64, r1, r0));
        jit.emit_ins(X86Instruction::alu_immediate(S64, 0xf7, 4, r3, 0, None));
        jit.emit_ins(X86Instruction::alu(S64, 0x01, REGISTER_SCRATCH, r2, None));
    }
}

#[cfg(test)]
mod tests {
    use {
        super::*,
        crate::create_program_runtime_environment,
        solana_account::AccountSharedData,
        solana_program_runtime::{
            execution_budget::SVMTransactionExecutionBudget, with_mock_invoke_context,
        },
        solana_pubkey::Pubkey,
        solana_sbpf::{
            assembler::assemble,
            ebpf::{
                MM_BYTECODE_START, MM_HEAP_START, MM_INPUT_START, MM_RODATA_START, MM_STACK_START,
            },
            elf::Executable,
            error::{EbpfError, ProgramResult},
            memory_region::{HostMemoryObject, MemoryMapping, MemoryRegion},
            verifier::RequisiteVerifier,
            vm::{CallFrame, EbpfVm, ExecutionMode},
        },
        solana_svm_feature_set::SVMFeatureSet,
        solana_svm_type_overrides::sync::Arc,
    };

    fn modes() -> impl Iterator<Item = (&'static str, ExecutionMode)> {
        [
            ("interpreter", ExecutionMode::Interpreted),
            #[cfg(all(not(target_os = "windows"), target_arch = "x86_64"))]
            ("JIT", ExecutionMode::Jit),
        ]
        .into_iter()
    }

    fn multi3_program(
        source: &str,
        enable_multi3_syscall: bool,
    ) -> Executable<InvokeContext<'static, 'static>> {
        let env = create_program_runtime_environment(
            &SVMFeatureSet {
                enable_multi3_syscall,
                ..SVMFeatureSet::all_enabled()
            },
            &SVMTransactionExecutionBudget::default(),
            false,
            false,
        )
        .unwrap();
        assert_eq!(
            env.get_function_registry()
                .lookup_by_key(0xdb0f6d13)
                .map(|(name, _)| name),
            enable_multi3_syscall.then_some(b"sol_multi3".as_slice()),
        );
        let executable = assemble(source, Arc::clone(&env)).unwrap();
        executable.verify::<RequisiteVerifier>().unwrap();
        #[cfg(all(not(target_os = "windows"), target_arch = "x86_64"))]
        executable.jit_compile().unwrap();
        executable
    }

    fn run_program(
        executable: &Executable<InvokeContext<'static, 'static>>,
        registers: [u64; 11],
        memory: &mut [u8],
        budget: u64,
        mode: &mut ExecutionMode,
    ) -> (u64, ProgramResult) {
        with_mock_invoke_context!(
            invoke_context,
            transaction_context,
            Vec::<(Pubkey, AccountSharedData)>::new()
        );
        let regions = vec![
            MemoryRegion::new_empty(MM_RODATA_START),
            MemoryRegion::new_empty(MM_BYTECODE_START),
            MemoryRegion::new_empty(MM_STACK_START),
            MemoryRegion::new_empty(MM_HEAP_START),
            MemoryRegion::new(HostMemoryObject::host(memory as *mut [u8]), MM_INPUT_START),
        ];
        // SAFETY: The input buffer remains live for the duration of this VM execution.
        let mapping = unsafe {
            MemoryMapping::from_regions(
                regions,
                executable.get_config(),
                executable.get_sbpf_version(),
            )
        }
        .unwrap();
        invoke_context
            .memory_contexts
            .mock_set_mapping_abi_v1(mapping);
        invoke_context.mock_set_remaining(budget);

        // SAFETY: As in program-runtime's VM entry point, reintroduce the
        // context's actual lifetime for this execution.
        let executable = unsafe {
            std::mem::transmute::<
                &Executable<InvokeContext<'static, 'static>>,
                &Executable<InvokeContext<'_, '_>>,
            >(executable)
        };
        let mut vm = EbpfVm::new(
            Arc::clone(executable.get_loader()),
            executable.get_sbpf_version(),
            &mut invoke_context,
            executable.get_config().stack_size(),
        );
        vm.registers[..11].copy_from_slice(&registers);
        let mut call_frames = vec![CallFrame::default(); executable.get_config().max_call_depth];
        vm.execute_program(executable, mode, &mut call_frames)
    }

    #[test]
    fn test_multi3_register_abi() {
        let executable = multi3_program(
            "syscall sol_multi3
             stxdw [r5+0], r0
             stxdw [r5+8], r1
             stxdw [r5+16], r2
             stxdw [r5+24], r3
             stxdw [r5+32], r4
             stxdw [r5+40], r5
             stxdw [r5+48], r6
             stxdw [r5+56], r7
             stxdw [r5+64], r8
             stxdw [r5+72], r9
             stxdw [r5+80], r10
             exit",
            true,
        );
        for (a, b) in [
            (0, u128::MAX),
            (1, u128::MAX),
            (u128::from(u64::MAX), u128::from(u64::MAX)),
            (1 << 127, 1),
            (1 << 127, 2),
            (u128::MAX, u128::MAX),
            (
                0x1234_5678_9abc_def0_fedc_ba98_7654_3210,
                0xf0f0_f0f0_f0f0_f0f0_0f0f_0f0f_0f0f_0f0f,
            ),
        ] {
            let registers = [
                0xff,
                a as u64,
                (a >> 64) as u64,
                b as u64,
                (b >> 64) as u64,
                MM_INPUT_START,
                6,
                7,
                8,
                9,
                10,
            ];
            let product = a.wrapping_mul(b);
            let mut expected = registers;
            expected[0] = product as u64;
            expected[2] = (product >> 64) as u64;

            for (backend, mut mode) in modes() {
                let mut memory = [0xbb; 88];
                let (consumed, result) =
                    run_program(&executable, registers, &mut memory, 13, &mut mode);
                assert_eq!(consumed, 13, "{backend}");
                assert_eq!(result.unwrap(), expected[0], "{backend}");
                let (words, _) = memory.as_chunks::<8>();
                for (register, (word, expected)) in words.iter().zip(expected).enumerate() {
                    assert_eq!(u64::from_le_bytes(*word), expected, "{backend} r{register}");
                }
            }
        }
    }

    #[test]
    fn test_multi3_metering_and_feature_gate() {
        let source = "syscall sol_multi3\nexit";
        let enabled = multi3_program(source, true);
        let disabled = multi3_program(source, false);
        let registers = [0, MM_INPUT_START, 3, 5, 7, MM_INPUT_START, 0, 0, 0, 0, 0];

        for (backend, mut mode) in modes() {
            let mut memory = [0xaa; 32];
            let (consumed, result) = run_program(&enabled, registers, &mut memory, 2, &mut mode);
            assert_eq!(consumed, 2, "{backend}");
            assert_eq!(result.unwrap(), MM_INPUT_START * 5, "{backend}");

            for budget in [0, 1] {
                let (consumed, result) =
                    run_program(&enabled, registers, &mut memory, budget, &mut mode);
                assert_eq!(consumed, budget, "{backend}");
                assert!(matches!(
                    result,
                    ProgramResult::Err(EbpfError::ExceededMaxInstructions)
                ));
            }

            let (_, result) = run_program(&disabled, registers, &mut memory, 2, &mut mode);
            assert!(matches!(
                result,
                ProgramResult::Err(EbpfError::UnsupportedInstruction)
            ));
            assert_eq!(memory, [0xaa; 32], "{backend}");
        }
    }
}
