// Run with: node .github/scripts/test-book-preview-deploy.cjs
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');

const workflow = readFileSync(resolve(__dirname, '../workflows/book-preview-deploy.yml'), 'utf8');
const step = workflow.split('      - name: Resolve and authorize pull request\n')[1];
const script = step.split('          script: |\n')[1].split('\n      - ')[0];
const authorize = new (Object.getPrototypeOf(async function () {}).constructor)(
  'github', 'context', 'core', script,
);

async function check({ association = 'COLLABORATOR', sameRepo = false,
  missingNumber = false, candidates, changePr = () => {}, apiError = false } = {}) {
  const head = { repo: { full_name: sameRepo ? 'sdd/kiddo' : 'cbueth/kiddo' },
    ref: 'book', sha: 'abc123' };
  const pr = { number: 666, author_association: association,
    base: { repo: { full_name: 'sdd/kiddo' } }, head: structuredClone(head) };
  changePr(pr);
  const run = { head_repository: head.repo, head_branch: head.ref, head_sha: head.sha,
    pull_requests: missingNumber ? [] : [{ number: 666 }] };
  const outputs = {};
  const failures = [];
  const github = { rest: {
    repos: { listPullRequestsAssociatedWithCommit: async args => {
      assert.equal(args.commit_sha, run.head_sha);
      return { data: candidates ?? [pr] };
    } },
    pulls: { get: async args => {
      assert.equal(args.pull_number, 666);
      if (apiError) throw new Error('GitHub unavailable');
      return { data: pr };
    } },
  } };
  await authorize(github, { repo: { owner: 'sdd', repo: 'kiddo' },
    payload: { workflow_run: run } }, {
    setFailed: message => failures.push(message),
    setOutput: (name, value) => { outputs[name] = value; },
  });
  return { outputs, failures };
}

(async () => {
  for (const association of ['COLLABORATOR', 'MEMBER', 'OWNER']) {
    for (const missingNumber of [false, true]) {
      assert.deepEqual(await check({ association, missingNumber }),
        { outputs: { number: '666' }, failures: [] });
    }
  }
  for (const association of ['CONTRIBUTOR', 'FIRST_TIMER', 'FIRST_TIME_CONTRIBUTOR', 'NONE', undefined]) {
    const result = await check({ changePr: pr => { pr.author_association = association; } });
    assert.deepEqual(result.outputs, {});
    assert.equal(result.failures.length, 1);
  }
  assert.deepEqual(await check({ sameRepo: true, association: 'NONE' }),
    { outputs: { number: '666' }, failures: [] });
  for (const changePr of [
    pr => { pr.base.repo.full_name = 'other/repo'; },
    pr => { pr.head.repo = null; },
    pr => { pr.head.repo.full_name = 'other/kiddo'; },
    pr => { pr.head.ref = 'other'; },
    pr => { pr.head.sha = 'newer'; },
  ]) {
    const result = await check({ changePr });
    assert.deepEqual(result.outputs, {});
    assert.equal(result.failures.length, 1);
  }
  for (const candidates of [[], [{ head: { repo: null } }]]) {
    const result = await check({ missingNumber: true, candidates });
    assert.deepEqual(result.outputs, {});
    assert.equal(result.failures.length, 1);
  }
  await assert.rejects(check({ apiError: true }), /GitHub unavailable/);
  assert.ok(workflow.indexOf('Resolve and authorize pull request') < workflow.indexOf('Download book preview'));
  console.log('Book preview authorization checks passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
